import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.schemas.lecture_summary import LectureSummary
from app.schemas.transcript import TranscriptItem, TranscriptSegment
from app.schemas.video import ExtractResponse, VideoItem
from app.services.lecture_summary import (
    GeminiAPIError,
    GeminiConfigurationError,
    GeminiQuotaExhaustedError,
)


def _sample_playlist_response() -> ExtractResponse:
    return ExtractResponse(
        input_url="https://www.youtube.com/playlist?list=PL_NLP_101",
        source_type="playlist",
        title="NLP Course",
        total_videos=3,
        videos=[
            VideoItem(
                video_id="v1",
                url="https://www.youtube.com/watch?v=v1",
                title="Lecture 1: Cleaning",
                duration=300.0,
                position=1,
            ),
            VideoItem(
                video_id="v2",
                url="https://www.youtube.com/watch?v=v2",
                title="Lecture 2: Tokenization",
                duration=420.0,
                position=2,
            ),
            VideoItem(
                video_id="v3",
                url="https://www.youtube.com/watch?v=v3",
                title="Lecture 3: Embeddings",
                duration=510.0,
                position=3,
            ),
        ],
    )


def _ok_transcript(video_id: str, title: str, text: str) -> TranscriptItem:
    return TranscriptItem(
        video_id=video_id,
        title=title,
        transcript=text,
        segments=[TranscriptSegment(text=text, start=0.0, duration=10.0)],
        language="en",
        is_generated=False,
    )


def _parse_sse_events(body: str) -> list[tuple[str, dict]]:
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


class TestPlaylistSummarizeSSE(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_playlist_sse_streams_summary_chunks_in_order(self) -> None:
        transcript_map = {
            "v1": _ok_transcript("v1", "Lecture 1: Cleaning", "Text cleaning removes noise."),
            "v2": _ok_transcript("v2", "Lecture 2: Tokenization", "Tokenization splits sentences into tokens."),
            "v3": _ok_transcript("v3", "Lecture 3: Embeddings", "Embeddings map words to dense vectors."),
        }
        fake_gemini = MagicMock()
        fake_gemini.models.generate_content.side_effect = [
            SimpleNamespace(text="Notes 1"),
            SimpleNamespace(text="Notes 2"),
            SimpleNamespace(text="Notes 3"),
        ]
        fake_gemini.models.generate_content_stream.side_effect = [
            iter([SimpleNamespace(text="Hinglish "), SimpleNamespace(text="explanation 1")]),
            iter([SimpleNamespace(text="Hinglish "), SimpleNamespace(text="explanation 2")]),
            iter([SimpleNamespace(text="Hinglish "), SimpleNamespace(text="explanation 3")]),
        ]

        def fake_fetch(video_input, languages=None):
            return transcript_map[video_input.video_id]

        with (
            patch(
                "app.api.routes.playlist.extract_video_links",
                return_value=_sample_playlist_response(),
            ),
            patch(
                "app.api.routes.playlist.fetch_transcript",
                side_effect=fake_fetch,
            ) as mock_fetch,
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
                "/api/playlist/summarize",
                json={
                    "url": "https://www.youtube.com/playlist?list=PL_NLP_101",
                    "languages": ["en", "hi"],
                    "model": "gemini-3.5-flash-lite",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))

        events = _parse_sse_events(response.text)
        self.assertEqual(
            [name for name, _ in events],
            [
                "playlist_started",
                "video_started",
                "summary_chunk",
                "summary_chunk",
                "video_completed",
                "video_started",
                "summary_chunk",
                "summary_chunk",
                "video_completed",
                "video_started",
                "summary_chunk",
                "summary_chunk",
                "video_completed",
                "playlist_completed",
            ],
        )

        # Verify summary_chunk payload shape and indexing per video.
        v1_chunks = [data for name, data in events if name == "summary_chunk" and data["video_id"] == "v1"]
        self.assertEqual(
            v1_chunks,
            [
                {"video_id": "v1", "chunk_index": 0, "text": "Hinglish "},
                {"video_id": "v1", "chunk_index": 1, "text": "explanation 1"},
            ],
        )

        completed = [data for name, data in events if name == "video_completed"]
        self.assertEqual([c["video"]["video_id"] for c in completed], ["v1", "v2", "v3"])
        self.assertEqual([c["video"]["position"] for c in completed], [1, 2, 3])
        self.assertEqual(
            [c["summary"]["final_explanation"] for c in completed],
            ["Hinglish explanation 1", "Hinglish explanation 2", "Hinglish explanation 3"],
        )

        final_event = events[-1][1]
        self.assertEqual(final_event["total_videos"], 3)
        self.assertEqual(final_event["transcripts_succeeded"], 3)
        self.assertEqual(final_event["transcripts_failed"], 0)
        self.assertEqual(final_event["summaries_succeeded"], 3)
        self.assertEqual(final_event["summaries_failed"], 0)
        self.assertEqual(mock_fetch.call_args.kwargs["languages"], ["en", "hi"])

    def test_cache_hit_streams_summary_chunks_without_gemini(self) -> None:
        cached_summary = LectureSummary(
            video_id="v1",
            title="Lecture 1: Cleaning",
            original_language="en",
            output_language="hinglish",
            model="gemini-3.5-flash-lite",
            chunk_summaries=[],
            final_explanation="Cached Hinglish explanation from SQLite.",
        )
        single_playlist = _sample_playlist_response()
        single_playlist.videos = single_playlist.videos[:1]
        single_playlist.total_videos = 1

        fake_cache = MagicMock()
        fake_cache.get.return_value = cached_summary

        with (
            patch(
                "app.api.routes.playlist.extract_video_links",
                return_value=single_playlist,
            ),
            patch(
                "app.api.routes.playlist.fetch_transcript",
                return_value=_ok_transcript("v1", "Lecture 1: Cleaning", "Text cleaning removes noise."),
            ),
            patch(
                "app.services.lecture_summary.get_default_summary_cache",
                return_value=fake_cache,
            ),
            patch(
                "app.services.lecture_summary.create_gemini_client",
                side_effect=AssertionError("Gemini must not be called on cache hit"),
            ),
        ):
            response = self.client.post(
                "/api/playlist/summarize",
                json={
                    "url": "https://www.youtube.com/playlist?list=PL_NLP_101",
                    "model": "gemini-3.5-flash-lite",
                },
            )

        self.assertEqual(response.status_code, 200)
        events = _parse_sse_events(response.text)
        self.assertEqual(
            [name for name, _ in events],
            ["playlist_started", "video_started", "summary_chunk", "video_completed", "playlist_completed"],
        )
        chunk_data = events[2][1]
        self.assertEqual(chunk_data["video_id"], "v1")
        self.assertEqual(chunk_data["chunk_index"], 0)
        self.assertEqual(chunk_data["text"], "Cached Hinglish explanation from SQLite.")
        self.assertEqual(events[3][1]["summary"]["final_explanation"], "Cached Hinglish explanation from SQLite.")

    def test_invalid_playlist_url_returns_400(self) -> None:
        response = self.client.post(
            "/api/playlist/summarize",
            json={"url": "https://example.com/not-a-playlist"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("invalid", response.json()["detail"].lower())

    def test_single_video_url_returns_400(self) -> None:
        response = self.client.post(
            "/api/playlist/summarize",
            json={"url": "https://www.youtube.com/watch?v=abc123"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("playlist", response.json()["detail"].lower())

    def test_metadata_extraction_failure_returns_502(self) -> None:
        with patch(
            "app.api.routes.playlist.extract_video_links",
            side_effect=RuntimeError("yt-dlp failed"),
        ):
            response = self.client.post(
                "/api/playlist/summarize",
                json={"url": "https://www.youtube.com/playlist?list=PL_NLP_101"},
            )
        self.assertEqual(response.status_code, 502)
        self.assertIn("yt-dlp failed", response.json()["detail"])

    def test_partial_transcript_failure_emits_video_failed_and_continues(self) -> None:
        transcript_map = {
            "v1": _ok_transcript("v1", "Lecture 1: Cleaning", "Text cleaning removes noise."),
            "v2": TranscriptItem(video_id="v2", title="Lecture 2: Tokenization", error="TranscriptsDisabled"),
            "v3": _ok_transcript("v3", "Lecture 3: Embeddings", "Embeddings map words to dense vectors."),
        }
        fake_gemini = MagicMock()
        fake_gemini.models.generate_content.side_effect = [
            SimpleNamespace(text="Notes 1"),
            SimpleNamespace(text="Notes 3"),
        ]
        fake_gemini.models.generate_content_stream.side_effect = [
            iter([SimpleNamespace(text="Summary 1")]),
            iter([SimpleNamespace(text="Summary 3")]),
        ]

        with (
            patch(
                "app.api.routes.playlist.extract_video_links",
                return_value=_sample_playlist_response(),
            ),
            patch(
                "app.api.routes.playlist.fetch_transcript",
                side_effect=lambda v, languages=None: transcript_map[v.video_id],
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
                "/api/playlist/summarize",
                json={"url": "https://www.youtube.com/playlist?list=PL_NLP_101"},
            )

        self.assertEqual(response.status_code, 200)
        events = _parse_sse_events(response.text)
        self.assertEqual(
            [name for name, _ in events],
            [
                "playlist_started",
                "video_started",
                "summary_chunk",
                "video_completed",
                "video_started",
                "video_failed",
                "video_started",
                "summary_chunk",
                "video_completed",
                "playlist_completed",
            ],
        )
        failed_data = [data for name, data in events if name == "video_failed"][0]
        self.assertEqual(failed_data["video"]["video_id"], "v2")
        self.assertEqual(failed_data["transcript_status"], "failed")
        self.assertEqual(failed_data["transcript_error"], "TranscriptsDisabled")
        self.assertEqual(failed_data["summary_status"], "skipped")
        self.assertIsNone(failed_data["summary"])

        final_event = events[-1][1]
        self.assertEqual(final_event["transcripts_succeeded"], 2)
        self.assertEqual(final_event["transcripts_failed"], 1)
        self.assertEqual(final_event["summaries_succeeded"], 2)
        self.assertEqual(final_event["summaries_failed"], 0)

    def test_partial_gemini_failure_emits_video_failed_and_continues(self) -> None:
        transcript_map = {
            "v1": _ok_transcript("v1", "Lecture 1: Cleaning", "Text cleaning removes noise."),
            "v2": _ok_transcript("v2", "Lecture 2: Tokenization", "Tokenization splits sentences into tokens."),
            "v3": _ok_transcript("v3", "Lecture 3: Embeddings", "Embeddings map words to dense vectors."),
        }

        def fake_stream(chunked, model=None, max_tokens=None, overlap_tokens=None):
            if chunked.video_id == "v2":
                yield ("chunk", "Partial text ")
                raise GeminiAPIError("504 Gateway Timeout")
            yield ("chunk", f"Hinglish summary for {chunked.video_id}")
            yield (
                "complete",
                LectureSummary(
                    video_id=chunked.video_id,
                    title=chunked.title,
                    original_language=chunked.language,
                    output_language="hinglish",
                    model="gemini-3.5-flash-lite",
                    chunk_summaries=[],
                    final_explanation=f"Hinglish summary for {chunked.video_id}",
                ),
            )

        with (
            patch(
                "app.api.routes.playlist.extract_video_links",
                return_value=_sample_playlist_response(),
            ),
            patch(
                "app.api.routes.playlist.fetch_transcript",
                side_effect=lambda v, languages=None: transcript_map[v.video_id],
            ),
            patch(
                "app.api.routes.playlist.summarize_lecture_stream",
                side_effect=fake_stream,
            ),
        ):
            response = self.client.post(
                "/api/playlist/summarize",
                json={"url": "https://www.youtube.com/playlist?list=PL_NLP_101"},
            )

        self.assertEqual(response.status_code, 200)
        events = _parse_sse_events(response.text)
        failed_data = [data for name, data in events if name == "video_failed"][0]
        self.assertEqual(failed_data["video"]["video_id"], "v2")
        self.assertEqual(failed_data["transcript_status"], "success")
        self.assertEqual(failed_data["summary_status"], "failed")
        self.assertIn("504 Gateway Timeout", failed_data["summary_error"])

        final_event = events[-1][1]
        self.assertEqual(final_event["transcripts_succeeded"], 3)
        self.assertEqual(final_event["summaries_succeeded"], 2)
        self.assertEqual(final_event["summaries_failed"], 1)

    def test_missing_api_key_emits_video_failed_and_stops_stream(self) -> None:
        transcript_map = {
            "v1": _ok_transcript("v1", "Lecture 1: Cleaning", "Text cleaning removes noise."),
            "v2": _ok_transcript("v2", "Lecture 2: Tokenization", "Tokenization splits sentences into tokens."),
            "v3": _ok_transcript("v3", "Lecture 3: Embeddings", "Embeddings map words to dense vectors."),
        }

        def fake_missing_key(chunked, model=None, max_tokens=None, overlap_tokens=None):
            raise GeminiConfigurationError("GEMINI_API_KEY is missing.")
            yield  # pragma: no cover

        with (
            patch(
                "app.api.routes.playlist.extract_video_links",
                return_value=_sample_playlist_response(),
            ),
            patch(
                "app.api.routes.playlist.fetch_transcript",
                side_effect=lambda v, languages=None: transcript_map[v.video_id],
            ),
            patch(
                "app.api.routes.playlist.summarize_lecture_stream",
                side_effect=fake_missing_key,
            ),
        ):
            response = self.client.post(
                "/api/playlist/summarize",
                json={"url": "https://www.youtube.com/playlist?list=PL_NLP_101"},
            )

        self.assertEqual(response.status_code, 200)
        events = _parse_sse_events(response.text)
        self.assertEqual(
            [name for name, _ in events],
            ["playlist_started", "video_started", "video_failed", "playlist_completed"],
        )
        self.assertIn("GEMINI_API_KEY", events[2][1]["summary_error"])
        self.assertEqual(events[-1][1]["summaries_failed"], 1)

    def test_daily_quota_exhaustion_emits_video_failed_and_stops_stream(self) -> None:
        transcript_map = {
            "v1": _ok_transcript("v1", "Lecture 1: Cleaning", "Text cleaning removes noise."),
            "v2": _ok_transcript("v2", "Lecture 2: Tokenization", "Tokenization splits sentences into tokens."),
            "v3": _ok_transcript("v3", "Lecture 3: Embeddings", "Embeddings map words to dense vectors."),
        }
        calls = 0

        def fake_quota_exceeded(chunked, model=None, max_tokens=None, overlap_tokens=None):
            nonlocal calls
            calls += 1
            raise GeminiQuotaExhaustedError(
                "Gemini daily quota exhausted. Wait for the daily reset, switch models, "
                "or use an API key with remaining quota."
            )
            yield  # pragma: no cover

        with (
            patch(
                "app.api.routes.playlist.extract_video_links",
                return_value=_sample_playlist_response(),
            ),
            patch(
                "app.api.routes.playlist.fetch_transcript",
                side_effect=lambda v, languages=None: transcript_map[v.video_id],
            ),
            patch(
                "app.api.routes.playlist.summarize_lecture_stream",
                side_effect=fake_quota_exceeded,
            ),
        ):
            response = self.client.post(
                "/api/playlist/summarize",
                json={"url": "https://www.youtube.com/playlist?list=PL_NLP_101"},
            )

        self.assertEqual(response.status_code, 200)
        events = _parse_sse_events(response.text)
        self.assertEqual(
            [name for name, _ in events],
            ["playlist_started", "video_started", "video_failed", "playlist_completed"],
        )
        self.assertEqual(calls, 1)
        self.assertIn("daily quota exhausted", events[2][1]["summary_error"].lower())
        self.assertEqual(events[-1][1]["summaries_failed"], 1)


if __name__ == "__main__":
    unittest.main()
