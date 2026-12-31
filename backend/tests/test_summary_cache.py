import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from app.core.config import settings
from app.schemas.lecture_summary import LectureSummarizeRequest, LectureSummary
from app.schemas.playlist_summary import PlaylistSummarizeRequest
from app.schemas.summarization import ChunkedTranscript, TranscriptChunk
from app.services.lecture_summary import GeminiAPIError, summarize_lecture
from app.services.summary_cache import LectureSummaryCache


def _sample_chunked(
    video_id: str = "nlp_vid_1",
    cleaned_text: str = "Tokenization splits sentences into tokens.",
) -> ChunkedTranscript:
    return ChunkedTranscript(
        video_id=video_id,
        title="NLP Lecture 1",
        language="en",
        cleaned_text=cleaned_text,
        total_tokens=10,
        total_chunks=1,
        chunks=[
            TranscriptChunk(
                index=0,
                text=cleaned_text,
                token_count=10,
                start_time=0.0,
                end_time=10.0,
                segment_count=1,
            )
        ],
    )


def _mock_gemini(responses: list[object]) -> MagicMock:
    client = MagicMock()
    client.models.generate_content.side_effect = responses
    return client


class TestSummaryCacheAndConfig(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.cache = LectureSummaryCache(db_path=Path(self._tmpdir.name) / "summary_cache.db")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_default_chunk_config_and_schema_defaults(self) -> None:
        self.assertEqual(settings.default_chunk_max_tokens, 3000)
        self.assertEqual(settings.default_chunk_overlap_tokens, 200)

        lec_req = LectureSummarizeRequest(transcript="Hello")
        self.assertEqual(lec_req.max_tokens, 3000)
        self.assertEqual(lec_req.overlap_tokens, 200)

        pl_req = PlaylistSummarizeRequest(url="https://www.youtube.com/playlist?list=PL123")
        self.assertEqual(pl_req.max_tokens, 3000)
        self.assertEqual(pl_req.overlap_tokens, 200)

    def test_cache_miss_then_hit_skips_gemini(self) -> None:
        chunked = _sample_chunked()
        client = _mock_gemini(
            [
                SimpleNamespace(text="Chunk notes"),
                SimpleNamespace(text="Detailed Hinglish explanation"),
            ]
        )

        first = summarize_lecture(
            chunked,
            client=client,
            model="gemini-3.5-flash-lite",
            max_tokens=3000,
            overlap_tokens=200,
            prompt_version="v2",
            cache=self.cache,
        )
        # Second identical call must hit SQLite and make zero extra Gemini calls.
        second = summarize_lecture(
            chunked,
            client=client,
            model="gemini-3.5-flash-lite",
            max_tokens=3000,
            overlap_tokens=200,
            prompt_version="v2",
            cache=self.cache,
        )

        self.assertEqual(client.models.generate_content.call_count, 2)
        self.assertEqual(first, second)
        self.assertEqual(second.final_explanation, "Detailed Hinglish explanation")

    def test_cache_invalidation_on_every_key_dimension(self) -> None:
        base_summary = LectureSummary(
            video_id="vid_1",
            title="NLP",
            original_language="en",
            output_language="hinglish",
            model="gemini-3.5-flash-lite",
            chunk_summaries=[],
            final_explanation="Cached Hinglish explanation",
        )
        self.cache.set(
            summary=base_summary,
            transcript_text="Original transcript text",
            max_tokens=3000,
            overlap_tokens=200,
            prompt_version="v2",
        )

        # Exact match -> hit
        self.assertIsNotNone(
            self.cache.get("vid_1", "Original transcript text", "gemini-3.5-flash-lite", 3000, 200, "v2")
        )
        # Different video_id -> miss
        self.assertIsNone(
            self.cache.get("vid_2", "Original transcript text", "gemini-3.5-flash-lite", 3000, 200, "v2")
        )
        # Changed transcript content -> miss
        self.assertIsNone(
            self.cache.get("vid_1", "Updated transcript text", "gemini-3.5-flash-lite", 3000, 200, "v2")
        )
        # Different model -> miss
        self.assertIsNone(
            self.cache.get("vid_1", "Original transcript text", "gemini-other-model", 3000, 200, "v2")
        )
        # Different max_tokens -> miss
        self.assertIsNone(
            self.cache.get("vid_1", "Original transcript text", "gemini-3.5-flash-lite", 2000, 200, "v2")
        )
        # Different overlap_tokens -> miss
        self.assertIsNone(
            self.cache.get("vid_1", "Original transcript text", "gemini-3.5-flash-lite", 3000, 150, "v2")
        )
        # Different prompt_version -> miss
        self.assertIsNone(
            self.cache.get("vid_1", "Original transcript text", "gemini-3.5-flash-lite", 3000, 200, "v3")
        )

    def test_failed_and_incomplete_summaries_are_never_cached(self) -> None:
        chunked = _sample_chunked(video_id="vid_fail")
        failing_client = _mock_gemini([RuntimeError("400 INVALID_ARGUMENT")])

        with self.assertRaises(GeminiAPIError):
            summarize_lecture(
                chunked,
                client=failing_client,
                model="gemini-3.5-flash-lite",
                max_tokens=3000,
                overlap_tokens=200,
                prompt_version="v2",
                cache=self.cache,
            )

        self.assertIsNone(
            self.cache.get(
                "vid_fail",
                chunked.cleaned_text,
                "gemini-3.5-flash-lite",
                3000,
                200,
                "v2",
            )
        )

        # Incomplete (blank final_explanation) summary must also be ignored.
        incomplete = LectureSummary(
            video_id="vid_incomplete",
            title="Incomplete",
            model="gemini-3.5-flash-lite",
            chunk_summaries=[],
            final_explanation="   ",
        )
        self.cache.set(
            summary=incomplete,
            transcript_text="Some text",
            max_tokens=3000,
            overlap_tokens=200,
            prompt_version="v2",
        )
        self.assertIsNone(
            self.cache.get("vid_incomplete", "Some text", "gemini-3.5-flash-lite", 3000, 200, "v2")
        )


if __name__ == "__main__":
    unittest.main()
