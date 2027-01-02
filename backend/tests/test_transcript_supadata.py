import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from youtube_transcript_api import _errors as ytt_errors

from app.schemas.transcript import TranscriptVideoInput
from app.services.transcript import (
    TranscriptCircuitBreaker,
    TranscriptRateLimiter,
    fetch_transcript,
)
from app.services.transcript_cache import TranscriptCache


class TestSupadataFallback(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.cache = TranscriptCache(db_path=Path(self._tmpdir.name) / "cache.db")
        self.limiter = TranscriptRateLimiter(min_interval_seconds=0.0, max_retries=0)
        self.breaker = TranscriptCircuitBreaker(failure_threshold=3, cooldown_seconds=60.0)
        self.video = TranscriptVideoInput(video_id="orjouLt2HWs", title="DeepMind Lecture")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _mock_supadata_response(self) -> MagicMock:
        payload = {
            "lang": "en",
            "availableLangs": ["en"],
            "content": [
                {"text": "Hello from Supadata", "offset": 1500, "duration": 2500},
                {"text": "fallback works", "offset": 4000, "duration": 2000},
            ],
        }
        resp = MagicMock()
        resp.read.return_value = json.dumps(payload).encode("utf-8")
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = False
        return resp

    def test_falls_back_to_supadata_on_ip_block_and_caches(self) -> None:
        mock_ytt = MagicMock()
        mock_ytt.fetch.side_effect = ytt_errors.RequestBlocked("orjouLt2HWs")

        with (
            patch.dict(os.environ, {"SUPADATA_API_KEY": "sd_test_key"}, clear=False),
            patch("app.services.transcript.YouTubeTranscriptApi", return_value=mock_ytt),
            patch(
                "app.services.transcript.urllib.request.urlopen",
                return_value=self._mock_supadata_response(),
            ),
        ):
            item = fetch_transcript(
                self.video,
                languages=["en"],
                cache=self.cache,
                rate_limiter=self.limiter,
                circuit_breaker=self.breaker,
            )

        self.assertIsNone(item.error)
        self.assertEqual(item.transcript, "Hello from Supadata fallback works")
        self.assertEqual(item.language, "en")
        self.assertEqual(len(item.segments), 2)
        self.assertAlmostEqual(item.segments[0].start, 1.5)
        self.assertAlmostEqual(item.segments[0].duration, 2.5)
        # Saved to SQLite cache for future free hits
        cached = self.cache.get("orjouLt2HWs", languages=["en"])
        self.assertIsNotNone(cached)
        assert cached is not None
        self.assertEqual(cached.transcript, "Hello from Supadata fallback works")

    def test_falls_back_to_supadata_when_circuit_breaker_open(self) -> None:
        for _ in range(3):
            self.breaker.record_rate_limit()
        self.assertTrue(self.breaker.is_open())

        with (
            patch.dict(os.environ, {"SUPADATA_API_KEY": "sd_test_key"}, clear=False),
            patch(
                "app.services.transcript.urllib.request.urlopen",
                return_value=self._mock_supadata_response(),
            ),
        ):
            item = fetch_transcript(
                self.video,
                languages=["en"],
                cache=self.cache,
                rate_limiter=self.limiter,
                circuit_breaker=self.breaker,
            )

        self.assertIsNone(item.error)
        self.assertEqual(item.transcript, "Hello from Supadata fallback works")
        self.assertFalse(self.breaker.is_open())

    def test_falls_back_to_supadata_on_403_forbidden(self) -> None:
        mock_ytt = MagicMock()
        mock_ytt.fetch.side_effect = RuntimeError(
            "Request to YouTube failed: 403 Client Error: Forbidden"
        )

        with (
            patch.dict(os.environ, {"SUPADATA_API_KEY": "sd_test_key"}, clear=False),
            patch("app.services.transcript.YouTubeTranscriptApi", return_value=mock_ytt),
            patch(
                "app.services.transcript.urllib.request.urlopen",
                return_value=self._mock_supadata_response(),
            ),
        ):
            item = fetch_transcript(
                self.video,
                languages=["en"],
                cache=self.cache,
                rate_limiter=self.limiter,
                circuit_breaker=self.breaker,
            )

        self.assertIsNone(item.error)
        self.assertEqual(item.transcript, "Hello from Supadata fallback works")


if __name__ == "__main__":
    unittest.main()
