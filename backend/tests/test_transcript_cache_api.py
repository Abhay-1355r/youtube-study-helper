import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.transcript_cache import TranscriptCache


class TestTranscriptCacheUploadAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "transcript_cache.db"
        self.cache = TranscriptCache(db_path=self.db_path)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _payload(self, transcript: str = "Hello world lecture") -> dict:
        return {
            "video_id": "abc12345678",
            "title": "Sample Lecture",
            "transcript": transcript,
            "segments": [{"text": "Hello world lecture", "start": 0.0, "duration": 2.5}],
            "language": "en",
            "is_generated": True,
        }

    def test_disabled_when_token_not_configured(self) -> None:
        with patch.dict(os.environ, {"TRANSCRIPT_SYNC_TOKEN": ""}, clear=False):
            resp = self.client.post("/api/transcripts/cache", json=self._payload())
        self.assertEqual(resp.status_code, 503)

    def test_rejects_missing_or_wrong_token(self) -> None:
        with patch.dict(os.environ, {"TRANSCRIPT_SYNC_TOKEN": "secret-token"}, clear=False):
            missing = self.client.post("/api/transcripts/cache", json=self._payload())
            wrong = self.client.post(
                "/api/transcripts/cache",
                json=self._payload(),
                headers={"X-Sync-Token": "wrong"},
            )
        self.assertEqual(missing.status_code, 401)
        self.assertEqual(wrong.status_code, 401)

    def test_rejects_blank_transcript(self) -> None:
        with patch.dict(os.environ, {"TRANSCRIPT_SYNC_TOKEN": "secret-token"}, clear=False):
            resp = self.client.post(
                "/api/transcripts/cache",
                json=self._payload(transcript="   "),
                headers={"X-Sync-Token": "secret-token"},
            )
        self.assertEqual(resp.status_code, 400)

    def test_caches_transcript_when_authorized(self) -> None:
        with (
            patch.dict(os.environ, {"TRANSCRIPT_SYNC_TOKEN": "secret-token"}, clear=False),
            patch(
                "app.api.routes.transcripts.get_default_cache",
                return_value=self.cache,
            ),
        ):
            resp = self.client.post(
                "/api/transcripts/cache",
                json=self._payload(),
                headers={"X-Sync-Token": "secret-token"},
            )

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(
            resp.json(),
            {
                "video_id": "abc12345678",
                "status": "cached",
                "language": "en",
                "segment_count": 1,
            },
        )
        cached = self.cache.get("abc12345678", languages=["en"])
        self.assertIsNotNone(cached)
        assert cached is not None
        self.assertEqual(cached.transcript, "Hello world lecture")
        self.assertEqual(cached.title, "Sample Lecture")


if __name__ == "__main__":
    unittest.main()
