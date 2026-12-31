import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.schemas.summarization import ChunkedTranscript, TranscriptChunk
from app.services.lecture_summary import (
    EmptyModelResponseError,
    GeminiAPIError,
    GeminiConfigurationError,
    GeminiQuotaExhaustedError,
    _generate_text,
    _stream_text,
    create_gemini_client,
    is_daily_quota_error,
    is_retryable_gemini_error,
    summarize_chunk,
    summarize_lecture,
    summarize_lecture_stream,
)


def _sample_chunked_lecture() -> ChunkedTranscript:
    chunks = [
        TranscriptChunk(
            index=0,
            text="Welcome to NLP Lecture 1. Tokenization splits raw text into words or subwords like BPE.",
            token_count=23,
            start_time=0.0,
            end_time=30.0,
            segment_count=2,
        ),
        TranscriptChunk(
            index=1,
            text="Word embeddings map tokens to dense vectors. Attention lets transformers weigh context dynamically.",
            token_count=24,
            start_time=25.0,
            end_time=60.0,
            segment_count=2,
        ),
    ]
    return ChunkedTranscript(
        video_id="nlp_lec_01",
        title="Introduction to NLP | Lecture 1",
        language="en",
        cleaned_text=" ".join(c.text for c in chunks),
        total_tokens=47,
        total_chunks=2,
        chunks=chunks,
    )


def _mock_client(responses: list[object]) -> MagicMock:
    client = MagicMock()
    client.models.generate_content.side_effect = responses
    return client


class TestLectureSummaryStage2(unittest.TestCase):
    def test_summarize_lecture_end_to_end_with_mocked_gemini(self) -> None:
        chunked = _sample_chunked_lecture()
        client = _mock_client(
            [
                SimpleNamespace(text="- Tokenization text ko words ya subwords (jaise BPE) mein todta hai."),
                SimpleNamespace(text="- Embeddings tokens ko vectors mein convert karte hain; Attention context weigh karta hai."),
                SimpleNamespace(
                    text=(
                        "### Lecture Summary (Easy Hinglish)\n"
                        "Is lecture mein humne NLP pipeline dekha: pehle tokenization se text ko "
                        "BPE subwords mein split karte hain, phir embeddings vectors banate hain, "
                        "aur finally attention mechanism se transformers context samajhte hain."
                    )
                ),
            ]
        )

        result = summarize_lecture(chunked, client=client, model="gemini-2.5-flash")

        self.assertEqual(result.video_id, "nlp_lec_01")
        self.assertEqual(result.title, "Introduction to NLP | Lecture 1")
        self.assertEqual(result.original_language, "en")
        self.assertEqual(result.output_language, "hinglish")
        self.assertEqual(result.model, "gemini-2.5-flash")
        self.assertEqual(len(result.chunk_summaries), 2)
        self.assertEqual(result.chunk_summaries[0].start_time, 0.0)
        self.assertEqual(result.chunk_summaries[1].end_time, 60.0)
        self.assertIn("Easy Hinglish", result.final_explanation)

        # Two chunk calls + one synthesis call = 3 total Gemini calls.
        self.assertEqual(client.models.generate_content.call_count, 3)

        chunk_call = client.models.generate_content.call_args_list[0]
        chunk_prompt = chunk_call.kwargs["contents"]
        self.assertIn("definition", chunk_prompt.lower())
        self.assertIn("working mechanism", chunk_prompt.lower())
        self.assertIn("do not skip information", chunk_prompt.lower())
        self.assertIn("unsupported", chunk_prompt.lower())

        synthesis_call = client.models.generate_content.call_args_list[2]
        synthesis_prompt = synthesis_call.kwargs["contents"]
        self.assertIn("Hinglish", synthesis_prompt)
        self.assertIn("teacher-style", synthesis_prompt)
        self.assertIn("source fidelity", synthesis_prompt.lower())
        self.assertIn("working mechanism", synthesis_prompt.lower())
        self.assertIn("relationship", synthesis_prompt.lower())
        self.assertIn("[illustrative example]", synthesis_prompt.lower())
        self.assertIn("key terminology table", synthesis_prompt.lower())
        self.assertIn("2-minute recap", synthesis_prompt.lower())
        self.assertIn("self-check quiz", synthesis_prompt.lower())
        self.assertIn("roman/latin", synthesis_prompt.lower())
        self.assertIn("repeat na hon", synthesis_prompt.lower())
        self.assertIn("BPE", synthesis_prompt)
        self.assertIn("Attention", synthesis_prompt)

    def test_summarize_chunk_handles_empty_response(self) -> None:
        chunk = _sample_chunked_lecture().chunks[0]
        client = _mock_client([SimpleNamespace(text="   ")])

        with self.assertRaises(EmptyModelResponseError):
            summarize_chunk(chunk, client=client)

        none_client = _mock_client([SimpleNamespace(text=None)])
        with self.assertRaises(EmptyModelResponseError):
            summarize_chunk(chunk, client=none_client)

    def test_summarize_chunk_wraps_api_error(self) -> None:
        chunk = _sample_chunked_lecture().chunks[0]
        client = _mock_client([RuntimeError("429 Quota exceeded")] * 4)

        with patch("app.services.lecture_summary.time.sleep") as mock_sleep:
            with self.assertRaises(GeminiAPIError) as ctx:
                summarize_chunk(chunk, client=client)
        self.assertIn("429 Quota exceeded", str(ctx.exception))
        # Retried up to 3 times with backoff before failing.
        self.assertEqual(client.models.generate_content.call_count, 4)
        self.assertEqual(mock_sleep.call_count, 3)

    def test_retry_succeeds_after_temporary_503_and_429(self) -> None:
        sleeps: list[float] = []
        client = _mock_client(
            [
                RuntimeError("503 UNAVAILABLE: high demand"),
                RuntimeError("429 RESOURCE_EXHAUSTED: rate limit"),
                SimpleNamespace(text="Recovered summary"),
            ]
        )

        text = _generate_text(
            client=client,
            model="gemini-3.5-flash-lite",
            prompt="Summarize",
            system_instruction="Be thorough",
            sleep_fn=sleeps.append,
        )

        self.assertEqual(text, "Recovered summary")
        self.assertEqual(client.models.generate_content.call_count, 3)
        self.assertEqual(sleeps, [1.0, 2.0])

    def test_retry_exhaustion_raises_gemini_api_error(self) -> None:
        sleeps: list[float] = []
        client = _mock_client([RuntimeError("503 UNAVAILABLE")] * 4)

        with self.assertRaises(GeminiAPIError) as ctx:
            _generate_text(
                client=client,
                model="gemini-3.5-flash-lite",
                prompt="Summarize",
                system_instruction="Be thorough",
                sleep_fn=sleeps.append,
            )

        self.assertIn("503 UNAVAILABLE", str(ctx.exception))
        self.assertEqual(client.models.generate_content.call_count, 4)
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])

    def test_permanent_errors_are_not_retried(self) -> None:
        for error_msg in (
            "400 INVALID_ARGUMENT: API_KEY_INVALID",
            "404 NOT_FOUND: model not found",
            "403 PERMISSION_DENIED",
        ):
            sleeps: list[float] = []
            client = _mock_client([RuntimeError(error_msg)])
            with self.assertRaises(GeminiAPIError):
                _generate_text(
                    client=client,
                    model="bad-model",
                    prompt="Summarize",
                    system_instruction="Be thorough",
                    sleep_fn=sleeps.append,
                )
            self.assertEqual(client.models.generate_content.call_count, 1)
            self.assertEqual(sleeps, [])

    def test_is_retryable_gemini_error_checks_status_and_message(self) -> None:
        class FakeAPIError(Exception):
            def __init__(self, msg: str, status_code: int) -> None:
                super().__init__(msg)
                self.status_code = status_code

        self.assertTrue(is_retryable_gemini_error(FakeAPIError("temporary", 503)))
        self.assertTrue(is_retryable_gemini_error(FakeAPIError("gateway timeout", 504)))
        self.assertTrue(is_retryable_gemini_error(FakeAPIError("rate limit", 429)))
        self.assertFalse(is_retryable_gemini_error(FakeAPIError("not found", 404)))
        self.assertFalse(is_retryable_gemini_error(FakeAPIError("unauthorized", 401)))

    def test_stream_text_retries_before_first_chunk_and_yields_all_chunks(self) -> None:
        sleeps: list[float] = []
        client = MagicMock()
        client.models.generate_content_stream.side_effect = [
            RuntimeError("504 Gateway Timeout"),
            iter([SimpleNamespace(text="Hello "), SimpleNamespace(text="Hinglish")]),
        ]

        chunks = list(
            _stream_text(
                client=client,
                model="gemini-3.5-flash-lite",
                prompt="Explain",
                system_instruction="Teacher style",
                sleep_fn=sleeps.append,
            )
        )

        self.assertEqual(chunks, ["Hello ", "Hinglish"])
        self.assertEqual(client.models.generate_content_stream.call_count, 2)
        self.assertEqual(sleeps, [1.0])

    def test_stream_text_does_not_retry_after_partial_output(self) -> None:
        sleeps: list[float] = []

        def broken_stream():
            yield SimpleNamespace(text="Partial ")
            raise RuntimeError("503 UNAVAILABLE")

        client = MagicMock()
        client.models.generate_content_stream.return_value = broken_stream()

        emitted: list[str] = []
        with self.assertRaises(GeminiAPIError):
            for text in _stream_text(
                client=client,
                model="gemini-3.5-flash-lite",
                prompt="Explain",
                system_instruction="Teacher style",
                sleep_fn=sleeps.append,
            ):
                emitted.append(text)

        self.assertEqual(emitted, ["Partial "])
        self.assertEqual(client.models.generate_content_stream.call_count, 1)
        self.assertEqual(sleeps, [])

    def test_stream_text_raises_on_empty_stream(self) -> None:
        client = MagicMock()
        client.models.generate_content_stream.return_value = iter([SimpleNamespace(text="")])

        with self.assertRaises(EmptyModelResponseError):
            list(
                _stream_text(
                    client=client,
                    model="gemini-3.5-flash-lite",
                    prompt="Explain",
                    system_instruction="Teacher style",
                )
            )

    def test_summarize_lecture_stream_never_caches_incomplete_summary(self) -> None:
        chunked = _sample_chunked_lecture()
        fake_cache = MagicMock()
        fake_cache.get.return_value = None

        def broken_stream():
            yield SimpleNamespace(text="Half explanation ")
            raise RuntimeError("504 Gateway Timeout")

        client = MagicMock()
        client.models.generate_content.side_effect = [
            SimpleNamespace(text="Notes 1"),
            SimpleNamespace(text="Notes 2"),
        ]
        client.models.generate_content_stream.return_value = broken_stream()

        with self.assertRaises(GeminiAPIError):
            list(
                summarize_lecture_stream(
                    chunked,
                    client=client,
                    model="gemini-3.5-flash-lite",
                    cache=fake_cache,
                )
            )

        fake_cache.set.assert_not_called()

    def test_daily_quota_vs_temporary_429_detection(self) -> None:
        daily_err = RuntimeError(
            "429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier "
            "requests per day limit exceeded"
        )
        temp_err = RuntimeError("429 RESOURCE_EXHAUSTED: rate limit exceeded, retry shortly")

        self.assertTrue(is_daily_quota_error(daily_err))
        self.assertFalse(is_retryable_gemini_error(daily_err))

        self.assertFalse(is_daily_quota_error(temp_err))
        self.assertTrue(is_retryable_gemini_error(temp_err))

    def test_daily_quota_fails_immediately_without_retries(self) -> None:
        sleeps: list[float] = []
        daily_err = RuntimeError("429 RESOURCE_EXHAUSTED: requests per day limit exceeded")

        # Non-streaming path
        client = _mock_client([daily_err])
        with self.assertRaises(GeminiQuotaExhaustedError) as ctx:
            _generate_text(
                client=client,
                model="gemini-3.5-flash-lite",
                prompt="Summarize",
                system_instruction="Be thorough",
                sleep_fn=sleeps.append,
            )
        self.assertIn("daily quota exhausted", str(ctx.exception).lower())
        self.assertEqual(client.models.generate_content.call_count, 1)
        self.assertEqual(sleeps, [])

        # Streaming path
        stream_client = MagicMock()
        stream_client.models.generate_content_stream.side_effect = daily_err
        with self.assertRaises(GeminiQuotaExhaustedError):
            list(
                _stream_text(
                    client=stream_client,
                    model="gemini-3.5-flash-lite",
                    prompt="Explain",
                    system_instruction="Teacher style",
                    sleep_fn=sleeps.append,
                )
            )
        self.assertEqual(stream_client.models.generate_content_stream.call_count, 1)
        self.assertEqual(sleeps, [])

    def test_create_gemini_client_requires_api_key(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(GeminiConfigurationError):
                create_gemini_client()

    def test_summarize_lecture_rejects_empty_chunks(self) -> None:
        empty_chunked = ChunkedTranscript(
            video_id="empty_01",
            cleaned_text="",
            total_tokens=0,
            total_chunks=0,
            chunks=[],
        )
        client = _mock_client([])

        with self.assertRaises(ValueError):
            summarize_lecture(empty_chunked, client=client)


if __name__ == "__main__":
    unittest.main()
