import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from youtube_transcript_api import _errors as ytt_errors

from app.schemas.transcript import TranscriptItem, TranscriptVideoInput
from app.services.transcript import (
    TranscriptCircuitBreaker,
    TranscriptRateLimiter,
    fetch_transcript,
    is_ip_blocked_error,
    is_permanent_transcript_error,
    is_rate_limit_error,
)
from app.services.transcript_cache import TranscriptCache


class _FakeTranscript(list):
    language_code = "en"
    is_generated = False


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class TestTranscriptResilience(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.cache = TranscriptCache(db_path=Path(self._tmpdir.name) / "cache.db")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_error_detection_helpers(self) -> None:
        self.assertTrue(is_rate_limit_error(ytt_errors.IpBlocked("vid1")))
        self.assertTrue(is_rate_limit_error(ytt_errors.RequestBlocked("vid1")))
        self.assertTrue(is_rate_limit_error(RuntimeError("HTTP 429 Too Many Requests")))
        self.assertFalse(is_rate_limit_error(ytt_errors.TranscriptsDisabled("vid1")))

        self.assertTrue(is_permanent_transcript_error(ytt_errors.TranscriptsDisabled("vid1")))
        self.assertTrue(is_permanent_transcript_error(ytt_errors.VideoUnavailable("vid1")))
        self.assertFalse(is_permanent_transcript_error(ytt_errors.IpBlocked("vid1")))

    def test_request_pacing_enforces_min_interval(self) -> None:
        clock = _FakeClock(start=10.0)
        sleeps: list[float] = []
        limiter = TranscriptRateLimiter(
            min_interval_seconds=0.5,
            clock=clock,
            sleep_fn=sleeps.append,
        )

        limiter.wait_turn()
        limiter.wait_turn()
        limiter.wait_turn()

        self.assertEqual(sleeps, [0.5, 1.0])

    def test_exponential_backoff_retries_and_caches_on_eventual_success(self) -> None:
        calls = 0
        sleeps: list[float] = []
        limiter = TranscriptRateLimiter(
            min_interval_seconds=0.0,
            max_retries=2,
            backoff_base_seconds=1.0,
            backoff_max_seconds=10.0,
        )
        breaker = TranscriptCircuitBreaker(failure_threshold=5, cooldown_seconds=60.0)

        class FakeAPI:
            def fetch(self, video_id, languages=None):
                nonlocal calls
                calls += 1
                if calls <= 2:
                    raise RuntimeError("HTTP Error 429: Too Many Requests")
                return _FakeTranscript([SimpleNamespace(text="Recovered", start=0.0, duration=2.0)])

        video = TranscriptVideoInput(video_id="vid_retry", title="Retry Video")
        with patch("app.services.transcript.YouTubeTranscriptApi", FakeAPI):
            result = fetch_transcript(
                video,
                cache=self.cache,
                rate_limiter=limiter,
                circuit_breaker=breaker,
                sleep_fn=sleeps.append,
            )

        self.assertEqual(calls, 3)
        self.assertEqual(sleeps, [1.0, 2.0])
        self.assertIsNone(result.error)
        self.assertEqual(result.transcript, "Recovered")
        self.assertIsNotNone(self.cache.get("vid_retry"))
        self.assertFalse(breaker.is_open())

    def test_circuit_breaker_opens_blocks_youtube_and_allows_cache_hits(self) -> None:
        clock = _FakeClock(start=0.0)
        sleeps: list[float] = []
        calls = 0

        limiter = TranscriptRateLimiter(
            min_interval_seconds=0.0,
            max_retries=3,
            backoff_base_seconds=1.0,
            clock=clock,
        )
        breaker = TranscriptCircuitBreaker(
            failure_threshold=2,
            cooldown_seconds=30.0,
            clock=clock,
        )

        # Pre-cache one video to prove cached reads bypass open circuit breaker.
        self.cache.set(
            TranscriptItem(
                video_id="vid_cached",
                title="Cached",
                transcript="Still served from cache",
                segments=[],
                language="en",
                is_generated=False,
            )
        )

        class FakeAPI:
            def fetch(self, video_id, languages=None):
                nonlocal calls
                calls += 1
                if breaker.is_open():
                    raise AssertionError("YouTube should not be called while circuit is open")
                if video_id == "vid_after_cooldown":
                    return _FakeTranscript([SimpleNamespace(text="Back online", start=0.0, duration=1.0)])
                raise RuntimeError("HTTP Error 429: Too Many Requests")

        with patch("app.services.transcript.YouTubeTranscriptApi", FakeAPI):
            # Trips circuit breaker on 2nd consecutive 429.
            res1 = fetch_transcript(
                TranscriptVideoInput(video_id="vid_rl"),
                cache=self.cache,
                rate_limiter=limiter,
                circuit_breaker=breaker,
                sleep_fn=sleeps.append,
            )
            self.assertIsNotNone(res1.error)
            self.assertEqual(calls, 2)
            self.assertEqual(sleeps, [1.0])
            self.assertTrue(breaker.is_open())
            self.assertIsNone(self.cache.get("vid_rl"))

            # Circuit open -> YouTube NOT called.
            res2 = fetch_transcript(
                TranscriptVideoInput(video_id="vid_blocked"),
                cache=self.cache,
                rate_limiter=limiter,
                circuit_breaker=breaker,
                sleep_fn=sleeps.append,
            )
            self.assertEqual(calls, 2)
            self.assertIn("circuit breaker open", (res2.error or "").lower())

            # Cache hit still succeeds while circuit is open.
            res_cached = fetch_transcript(
                TranscriptVideoInput(video_id="vid_cached"),
                cache=self.cache,
                rate_limiter=limiter,
                circuit_breaker=breaker,
                sleep_fn=sleeps.append,
            )
            self.assertEqual(res_cached.transcript, "Still served from cache")
            self.assertIsNone(res_cached.error)

            # After cooldown expires, a probe request succeeds and closes the circuit.
            clock.advance(31.0)
            res3 = fetch_transcript(
                TranscriptVideoInput(video_id="vid_after_cooldown"),
                cache=self.cache,
                rate_limiter=limiter,
                circuit_breaker=breaker,
                sleep_fn=sleeps.append,
            )
            self.assertIsNone(res3.error)
            self.assertEqual(res3.transcript, "Back online")
            self.assertFalse(breaker.is_open())

    def test_permanent_error_never_retries_or_trips_breaker(self) -> None:
        calls = 0
        sleeps: list[float] = []
        limiter = TranscriptRateLimiter(min_interval_seconds=0.0, max_retries=3)
        breaker = TranscriptCircuitBreaker(failure_threshold=1, cooldown_seconds=60.0)

        class FakeAPI:
            def fetch(self, video_id, languages=None):
                nonlocal calls
                calls += 1
                raise ytt_errors.TranscriptsDisabled(video_id)

        with patch("app.services.transcript.YouTubeTranscriptApi", FakeAPI):
            result = fetch_transcript(
                TranscriptVideoInput(video_id="vid_disabled"),
                cache=self.cache,
                rate_limiter=limiter,
                circuit_breaker=breaker,
                sleep_fn=sleeps.append,
            )

        self.assertEqual(calls, 1)
        self.assertEqual(sleeps, [])
        self.assertFalse(breaker.is_open())
        self.assertIsNotNone(result.error)
        self.assertIsNone(self.cache.get("vid_disabled"))

    def test_ip_blocked_does_not_retry_and_records_on_breaker(self) -> None:
        calls = 0
        sleeps: list[float] = []
        limiter = TranscriptRateLimiter(min_interval_seconds=0.0, max_retries=3)
        breaker = TranscriptCircuitBreaker(failure_threshold=1, cooldown_seconds=60.0)

        class FakeAPI:
            def fetch(self, video_id, languages=None):
                nonlocal calls
                calls += 1
                raise ytt_errors.IpBlocked(video_id)

        self.assertTrue(is_ip_blocked_error(ytt_errors.IpBlocked("u3b-W1NgYa4")))
        with patch("app.services.transcript.YouTubeTranscriptApi", FakeAPI):
            result = fetch_transcript(
                TranscriptVideoInput(video_id="u3b-W1NgYa4"),
                cache=self.cache,
                rate_limiter=limiter,
                circuit_breaker=breaker,
                sleep_fn=sleeps.append,
            )

        self.assertEqual(calls, 1)
        self.assertEqual(sleeps, [])
        self.assertTrue(breaker.is_open())
        self.assertIsNotNone(result.error)
        self.assertIsNone(self.cache.get("u3b-W1NgYa4"))


if __name__ == "__main__":
    unittest.main()
