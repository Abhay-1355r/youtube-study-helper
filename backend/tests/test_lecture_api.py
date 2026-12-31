import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.schemas.transcript import TranscriptItem, TranscriptSegment
from app.schemas.video import ExtractResponse, VideoItem
from app.services.lecture_summary import GeminiConfigurationError


def _mock_gemini_client(responses: list[object]) -> MagicMock:
    client = MagicMock()
    client.models.generate_content.side_effect = responses
    return client


class TestLectureSummarizeAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_summarize_with_plain_transcript(self) -> None:
        fake_gemini = _mock_gemini_client(
            [
                SimpleNamespace(text="Tokenization text ko tokens mein split karta hai."),
                SimpleNamespace(text="Is lecture mein humne tokenization ko easy Hinglish mein samjha."),
            ]
        )

        with patch("app.services.lecture_summary.create_gemini_client", return_value=fake_gemini):
            response = self.client.post(
                "/api/lecture/summarize",
                json={
                    "video_id": "vid_plain",
                    "title": "NLP Basics",
                    "transcript": "[Music] Tokenization splits raw text into words or subwords like BPE.",
                    "language": "en",
                    "model": "gemini-3.5-flash-lite",
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["video_id"], "vid_plain")
        self.assertEqual(body["title"], "NLP Basics")
        self.assertEqual(body["original_language"], "en")
        self.assertEqual(body["output_language"], "hinglish")
        self.assertEqual(body["model"], "gemini-3.5-flash-lite")
        self.assertEqual(len(body["chunk_summaries"]), 1)
        self.assertIsNone(body["chunk_summaries"][0]["start_time"])
        self.assertIn("Hinglish", body["final_explanation"])

    def test_summarize_with_timestamped_segments(self) -> None:
        fake_gemini = _mock_gemini_client(
            [
                SimpleNamespace(text="Part 1 notes on tokenization."),
                SimpleNamespace(text="Part 2 notes on embeddings."),
                SimpleNamespace(text="Complete teacher-style Hinglish explanation."),
            ]
        )

        with patch("app.services.lecture_summary.create_gemini_client", return_value=fake_gemini):
            response = self.client.post(
                "/api/lecture/summarize",
                json={
                    "video_id": "vid_seg",
                    "title": "NLP Pipeline",
                    "segments": [
                        {
                            "text": "Tokenization breaks sentences into smaller units called tokens like words or BPE subwords.",
                            "start": 0.0,
                            "duration": 10.0,
                        },
                        {
                            "text": "Word embeddings map tokens to dense vectors where similar meanings sit close together.",
                            "start": 10.0,
                            "duration": 12.0,
                        },
                    ],
                    "max_tokens": 30,
                    "overlap_tokens": 5,
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(len(body["chunk_summaries"]), 2)
        self.assertEqual(body["chunk_summaries"][0]["start_time"], 0.0)
        self.assertEqual(body["chunk_summaries"][1]["end_time"], 22.0)
        self.assertEqual(body["final_explanation"], "Complete teacher-style Hinglish explanation.")

    def test_summarize_empty_transcript_returns_400(self) -> None:
        response = self.client.post(
            "/api/lecture/summarize",
            json={"transcript": "[Music]   \n  "},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("no usable text", response.json()["detail"].lower())

    def test_summarize_invalid_overlap_returns_400(self) -> None:
        response = self.client.post(
            "/api/lecture/summarize",
            json={
                "transcript": "Tokenization is the first step in NLP.",
                "max_tokens": 100,
                "overlap_tokens": 100,
            },
        )
        self.assertEqual(response.status_code, 400)

    def test_summarize_missing_api_key_returns_500(self) -> None:
        with patch(
            "app.services.lecture_summary.create_gemini_client",
            side_effect=GeminiConfigurationError("GEMINI_API_KEY is missing."),
        ):
            response = self.client.post(
                "/api/lecture/summarize",
                json={"transcript": "Tokenization splits sentences into tokens."},
            )
        self.assertEqual(response.status_code, 500)
        self.assertIn("GEMINI_API_KEY", response.json()["detail"])

    def test_summarize_gemini_api_error_returns_502(self) -> None:
        fake_gemini = _mock_gemini_client([RuntimeError("503 UNAVAILABLE")] * 4)
        with (
            patch("app.services.lecture_summary.create_gemini_client", return_value=fake_gemini),
            patch("app.services.lecture_summary.time.sleep"),
        ):
            response = self.client.post(
                "/api/lecture/summarize",
                json={"transcript": "Tokenization splits sentences into tokens."},
            )
        self.assertEqual(response.status_code, 502)
        self.assertIn("503 UNAVAILABLE", response.json()["detail"])

    def test_summarize_empty_model_response_returns_502(self) -> None:
        fake_gemini = _mock_gemini_client([SimpleNamespace(text="   ")])
        with patch("app.services.lecture_summary.create_gemini_client", return_value=fake_gemini):
            response = self.client.post(
                "/api/lecture/summarize",
                json={"transcript": "Tokenization splits sentences into tokens."},
            )
        self.assertEqual(response.status_code, 502)
        self.assertIn("empty response", response.json()["detail"].lower())


class TestLectureFromUrlAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def _sample_video_response(self) -> ExtractResponse:
        return ExtractResponse(
            input_url="https://www.youtube.com/watch?v=nlp123",
            source_type="video",
            title="NLP Lecture 1",
            total_videos=1,
            videos=[
                VideoItem(
                    video_id="nlp123",
                    url="https://www.youtube.com/watch?v=nlp123",
                    title="NLP Lecture 1",
                    duration=600.0,
                    position=1,
                )
            ],
        )

    def _sample_transcript_item(self) -> TranscriptItem:
        return TranscriptItem(
            video_id="nlp123",
            title="NLP Lecture 1",
            transcript="Tokenization splits sentences into tokens. Embeddings map words to vectors.",
            segments=[
                TranscriptSegment(
                    text="Tokenization splits sentences into tokens.",
                    start=0.0,
                    duration=10.0,
                ),
                TranscriptSegment(
                    text="Embeddings map words to vectors.",
                    start=10.0,
                    duration=12.0,
                ),
            ],
            language="en",
            is_generated=False,
        )

    def test_from_url_success(self) -> None:
        fake_gemini = _mock_gemini_client(
            [
                SimpleNamespace(text="Tokenization aur embeddings ke detailed notes."),
                SimpleNamespace(text="Is lecture mein humne tokenization aur embeddings easy Hinglish mein samjha."),
            ]
        )

        with (
            patch(
                "app.api.routes.lecture.extract_video_links",
                return_value=self._sample_video_response(),
            ) as mock_extract,
            patch(
                "app.api.routes.lecture.fetch_transcript",
                return_value=self._sample_transcript_item(),
            ) as mock_fetch,
            patch(
                "app.services.lecture_summary.create_gemini_client",
                return_value=fake_gemini,
            ),
        ):
            response = self.client.post(
                "/api/lecture/from-url",
                json={
                    "url": "https://www.youtube.com/watch?v=nlp123",
                    "languages": ["en", "hi"],
                    "model": "gemini-3.5-flash-lite",
                },
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["video"]["video_id"], "nlp123")
        self.assertEqual(body["video"]["title"], "NLP Lecture 1")
        self.assertEqual(body["summary"]["video_id"], "nlp123")
        self.assertEqual(body["summary"]["original_language"], "en")
        self.assertEqual(body["summary"]["output_language"], "hinglish")
        self.assertEqual(body["summary"]["model"], "gemini-3.5-flash-lite")
        self.assertIn("Hinglish", body["summary"]["final_explanation"])
        mock_extract.assert_called_once_with("https://www.youtube.com/watch?v=nlp123")
        self.assertEqual(mock_fetch.call_args.kwargs["languages"], ["en", "hi"])

    def test_from_url_invalid_url_returns_400(self) -> None:
        response = self.client.post(
            "/api/lecture/from-url",
            json={"url": "https://example.com/not-youtube"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("invalid", response.json()["detail"].lower())

    def test_from_url_playlist_url_returns_400(self) -> None:
        response = self.client.post(
            "/api/lecture/from-url",
            json={"url": "https://www.youtube.com/playlist?list=PL12345"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("playlist", response.json()["detail"].lower())

    def test_from_url_metadata_failure_returns_502(self) -> None:
        with patch(
            "app.api.routes.lecture.extract_video_links",
            side_effect=RuntimeError("yt-dlp failed"),
        ):
            response = self.client.post(
                "/api/lecture/from-url",
                json={"url": "https://www.youtube.com/watch?v=nlp123"},
            )
        self.assertEqual(response.status_code, 502)
        self.assertIn("yt-dlp failed", response.json()["detail"])

    def test_from_url_unavailable_transcript_returns_422(self) -> None:
        with (
            patch(
                "app.api.routes.lecture.extract_video_links",
                return_value=self._sample_video_response(),
            ),
            patch(
                "app.api.routes.lecture.fetch_transcript",
                return_value=TranscriptItem(
                    video_id="nlp123",
                    title="NLP Lecture 1",
                    error="TranscriptsDisabled",
                ),
            ),
        ):
            response = self.client.post(
                "/api/lecture/from-url",
                json={"url": "https://www.youtube.com/watch?v=nlp123"},
            )
        self.assertEqual(response.status_code, 422)
        self.assertIn("TranscriptsDisabled", response.json()["detail"])

    def test_from_url_gemini_error_returns_502(self) -> None:
        fake_gemini = _mock_gemini_client([RuntimeError("503 UNAVAILABLE")] * 4)
        with (
            patch(
                "app.api.routes.lecture.extract_video_links",
                return_value=self._sample_video_response(),
            ),
            patch(
                "app.api.routes.lecture.fetch_transcript",
                return_value=self._sample_transcript_item(),
            ),
            patch(
                "app.services.lecture_summary.create_gemini_client",
                return_value=fake_gemini,
            ),
            patch("app.services.lecture_summary.time.sleep"),
        ):
            response = self.client.post(
                "/api/lecture/from-url",
                json={"url": "https://www.youtube.com/watch?v=nlp123"},
            )
        self.assertEqual(response.status_code, 502)
        self.assertIn("503 UNAVAILABLE", response.json()["detail"])

    def test_from_url_missing_api_key_returns_500(self) -> None:
        with (
            patch(
                "app.api.routes.lecture.extract_video_links",
                return_value=self._sample_video_response(),
            ),
            patch(
                "app.api.routes.lecture.fetch_transcript",
                return_value=self._sample_transcript_item(),
            ),
            patch(
                "app.services.lecture_summary.create_gemini_client",
                side_effect=GeminiConfigurationError("GEMINI_API_KEY is missing."),
            ),
        ):
            response = self.client.post(
                "/api/lecture/from-url",
                json={"url": "https://www.youtube.com/watch?v=nlp123"},
            )
        self.assertEqual(response.status_code, 500)
        self.assertIn("GEMINI_API_KEY", response.json()["detail"])


class TestLectureFromUrlStreamAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def _parse_sse(self, body: str) -> list[tuple[str, dict]]:
        import json

        events: list[tuple[str, dict]] = []
        for block in body.strip().split("\n\n"):
            if not block.strip():
                continue
            event_name = ""
            data_raw = ""
            for line in block.splitlines():
                if line.startswith("event: "):
                    event_name = line[len("event: ") :]
                elif line.startswith("data: "):
                    data_raw = line[len("data: ") :]
            events.append((event_name, json.loads(data_raw)))
        return events

    def _sample_video_response(self) -> ExtractResponse:
        return ExtractResponse(
            input_url="https://www.youtube.com/watch?v=nlp123",
            source_type="video",
            title="NLP Lecture 1",
            total_videos=1,
            videos=[
                VideoItem(
                    video_id="nlp123",
                    url="https://www.youtube.com/watch?v=nlp123",
                    title="NLP Lecture 1",
                    duration=600.0,
                    position=1,
                )
            ],
        )

    def _sample_transcript_item(self) -> TranscriptItem:
        return TranscriptItem(
            video_id="nlp123",
            title="NLP Lecture 1",
            transcript="Tokenization splits sentences into tokens.",
            segments=[
                TranscriptSegment(
                    text="Tokenization splits sentences into tokens.",
                    start=0.0,
                    duration=10.0,
                )
            ],
            language="en",
            is_generated=False,
        )

    def test_from_url_stream_emits_summary_chunks_and_completed(self) -> None:
        fake_gemini = MagicMock()
        fake_gemini.models.generate_content.side_effect = [SimpleNamespace(text="Notes 1")]
        fake_gemini.models.generate_content_stream.return_value = iter(
            [SimpleNamespace(text="Hinglish "), SimpleNamespace(text="streaming notes.")]
        )

        with (
            patch(
                "app.api.routes.lecture.extract_video_links",
                return_value=self._sample_video_response(),
            ),
            patch(
                "app.api.routes.lecture.fetch_transcript",
                return_value=self._sample_transcript_item(),
            ),
            patch(
                "app.services.lecture_summary.create_gemini_client",
                return_value=fake_gemini,
            ),
            patch(
                "app.services.lecture_summary.get_default_summary_cache",
                return_value=MagicMock(get=MagicMock(return_value=None)),
            ),
        ):
            response = self.client.post(
                "/api/lecture/from-url/stream",
                json={"url": "https://www.youtube.com/watch?v=nlp123", "languages": ["en", "hi"]},
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        events = self._parse_sse(response.text)
        self.assertEqual(
            [name for name, _ in events],
            ["video_started", "summary_chunk", "summary_chunk", "video_completed"],
        )
        self.assertEqual(
            events[1][1],
            {"video_id": "nlp123", "chunk_index": 0, "text": "Hinglish "},
        )
        self.assertEqual(
            events[2][1],
            {"video_id": "nlp123", "chunk_index": 1, "text": "streaming notes."},
        )
        self.assertEqual(
            events[3][1]["summary"]["final_explanation"],
            "Hinglish streaming notes.",
        )

    def test_from_url_stream_rejects_playlist_and_invalid(self) -> None:
        r_invalid = self.client.post(
            "/api/lecture/from-url/stream",
            json={"url": "https://example.com"},
        )
        self.assertEqual(r_invalid.status_code, 400)

        r_playlist = self.client.post(
            "/api/lecture/from-url/stream",
            json={"url": "https://www.youtube.com/playlist?list=PL123"},
        )
        self.assertEqual(r_playlist.status_code, 400)

    def test_from_url_stream_emits_video_failed_on_unavailable_transcript(self) -> None:
        with (
            patch(
                "app.api.routes.lecture.extract_video_links",
                return_value=self._sample_video_response(),
            ),
            patch(
                "app.api.routes.lecture.fetch_transcript",
                return_value=TranscriptItem(video_id="nlp123", error="TranscriptsDisabled"),
            ),
        ):
            response = self.client.post(
                "/api/lecture/from-url/stream",
                json={"url": "https://www.youtube.com/watch?v=nlp123"},
            )

        self.assertEqual(response.status_code, 200)
        events = self._parse_sse(response.text)
        self.assertEqual([name for name, _ in events], ["video_started", "video_failed"])
        self.assertIn("TranscriptsDisabled", events[1][1]["error"])


if __name__ == "__main__":
    unittest.main()
