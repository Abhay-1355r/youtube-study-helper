import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.schemas.transcript import TranscriptItem, TranscriptVideoInput
from app.services.transcript import extract_all, fetch_transcript
from app.services.transcript_cache import TranscriptCache


class _FakeTranscript(list):
    language_code = "en"
    is_generated = False


class TestTranscriptCache(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_cache.db"
        self.cache = TranscriptCache(db_path=self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_cache_miss_fetches_and_persists_transcript(self) -> None:
        calls = 0

        class FakeAPI:
            def fetch(self, video_id, languages=None):
                nonlocal calls
                calls += 1
                return _FakeTranscript(
                    [
                        SimpleNamespace(text="Hello NLP", start=0.0, duration=3.0),
                        SimpleNamespace(text="Welcome to lecture one", start=3.0, duration=4.5),
                    ]
                )

        video = TranscriptVideoInput(video_id="vid_miss_1", title="NLP Lec 1")
        with patch("app.services.transcript.YouTubeTranscriptApi", FakeAPI):
            result = fetch_transcript(video, cache=self.cache)

        self.assertEqual(calls, 1)
        self.assertIsNone(result.error)
        self.assertEqual(result.transcript, "Hello NLP Welcome to lecture one")
        self.assertEqual(len(result.segments), 2)
        self.assertEqual(result.language, "en")
        self.assertFalse(result.is_generated)

        meta = self.cache.get_metadata("vid_miss_1")
        self.assertIsNotNone(meta)
        assert meta is not None
        self.assertEqual(meta["video_id"], "vid_miss_1")
        self.assertEqual(meta["language"], "en")
        self.assertTrue(meta["fetched_at"])

    def test_cache_hit_skips_youtube_request(self) -> None:
        calls = 0

        class FakeAPI:
            def fetch(self, video_id, languages=None):
                nonlocal calls
                calls += 1
                return _FakeTranscript(
                    [SimpleNamespace(text="Cached text", start=1.5, duration=2.5)]
                )

        video = TranscriptVideoInput(video_id="vid_hit_1", title="Cached Lecture")
        with patch("app.services.transcript.YouTubeTranscriptApi", FakeAPI):
            first = fetch_transcript(video, cache=self.cache)
            second = fetch_transcript(video, cache=self.cache)

        self.assertEqual(calls, 1)
        self.assertEqual(first.transcript, second.transcript)
        self.assertEqual(first.segments, second.segments)
        self.assertEqual(first.language, second.language)
        self.assertIsNone(second.error)

    def test_failed_fetch_is_not_cached(self) -> None:
        calls = 0

        class FakeAPI:
            def fetch(self, video_id, languages=None):
                nonlocal calls
                calls += 1
                raise RuntimeError("TranscriptsDisabled")

        video = TranscriptVideoInput(video_id="vid_fail_1", title="No Captions")
        with patch("app.services.transcript.YouTubeTranscriptApi", FakeAPI):
            first = fetch_transcript(video, cache=self.cache)
            second = fetch_transcript(video, cache=self.cache)

        self.assertEqual(calls, 2)
        self.assertEqual(first.error, "TranscriptsDisabled")
        self.assertEqual(second.error, "TranscriptsDisabled")
        self.assertIsNone(self.cache.get("vid_fail_1"))
        self.assertIsNone(self.cache.get_metadata("vid_fail_1"))

    def test_extract_all_uses_cache_and_only_fetches_misses(self) -> None:
        fetched_ids: list[str] = []

        # Pre-populate cache with vid_cached
        self.cache.set(
            TranscriptItem(
                video_id="vid_cached",
                title="Already Cached",
                transcript="From SQLite cache",
                segments=[],
                language="en",
                is_generated=False,
            )
        )

        class FakeAPI:
            def fetch(self, video_id, languages=None):
                fetched_ids.append(video_id)
                if video_id == "vid_error":
                    raise RuntimeError("IpBlocked")
                return _FakeTranscript([SimpleNamespace(text="Fresh fetch", start=0.0, duration=2.0)])

        videos = [
            TranscriptVideoInput(video_id="vid_cached", title="Already Cached"),
            TranscriptVideoInput(video_id="vid_new", title="New Video"),
            TranscriptVideoInput(video_id="vid_error", title="Failing Video"),
        ]

        with patch("app.services.transcript.YouTubeTranscriptApi", FakeAPI):
            results, _, _ = extract_all(videos, workers=3, cache=self.cache)

        self.assertNotIn("vid_cached", fetched_ids)
        self.assertIn("vid_new", fetched_ids)
        self.assertIn("vid_error", fetched_ids)

        by_id = {r.video_id: r for r in results}
        self.assertEqual(by_id["vid_cached"].transcript, "From SQLite cache")
        self.assertEqual(by_id["vid_new"].transcript, "Fresh fetch")
        self.assertEqual(by_id["vid_error"].error, "IpBlocked")
        self.assertIsNotNone(self.cache.get("vid_new"))
        self.assertIsNone(self.cache.get("vid_error"))

    def test_cache_respects_matching_and_mismatching_languages(self) -> None:
        calls: list[list[str]] = []

        class FakeHindiTranscript(list):
            language_code = "hi"
            is_generated = False

        class FakeAPI:
            def fetch(self, video_id, languages=None):
                calls.append(list(languages or []))
                if languages and "hi" in languages:
                    return FakeHindiTranscript(
                        [SimpleNamespace(text="Namaste NLP", start=0.0, duration=2.0)]
                    )
                return _FakeTranscript(
                    [SimpleNamespace(text="Hello NLP", start=0.0, duration=2.0)]
                )

        video = TranscriptVideoInput(video_id="vid_lang_1", title="Multilingual Lecture")
        with patch("app.services.transcript.YouTubeTranscriptApi", FakeAPI):
            en_first = fetch_transcript(video, languages=["en"], cache=self.cache)
            # Same language -> cache hit (no new YouTube call)
            en_second = fetch_transcript(video, languages=["en"], cache=self.cache)
            # Different explicit language -> cache miss (must fetch Hindi)
            hi_fetch = fetch_transcript(video, languages=["hi"], cache=self.cache)
            # Requesting English again now misses because cached row is Hindi
            self.assertIsNone(self.cache.get("vid_lang_1", languages=["en"]))
            # Requesting Hindi hits cache
            hi_cached = self.cache.get("vid_lang_1", languages=["hi"])

        self.assertEqual(en_first.transcript, "Hello NLP")
        self.assertEqual(en_second.transcript, "Hello NLP")
        self.assertEqual(hi_fetch.transcript, "Namaste NLP")
        self.assertEqual(hi_fetch.language, "hi")
        self.assertIsNotNone(hi_cached)
        assert hi_cached is not None
        self.assertEqual(hi_cached.transcript, "Namaste NLP")
        self.assertEqual(calls, [["en"], ["hi"]])

    def test_cache_connection_closes_cleanly_on_error(self) -> None:
        # Insert an invalid JSON row to trigger an exception during get().
        with self.cache._connect() as conn:
            conn.execute(
                """
                INSERT INTO transcript_cache (
                    video_id, title, transcript, segments_json, language, is_generated, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("vid_corrupt", "Bad", "text", "{not-json", "en", 0, "2026-01-01T00:00:00+00:00"),
            )
            conn.commit()
        conn.close()

        with self.assertRaises(ValueError):
            self.cache.get("vid_corrupt")


if __name__ == "__main__":
    unittest.main()
