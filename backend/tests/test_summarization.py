import unittest

from app.schemas.transcript import TranscriptItem, TranscriptSegment
from app.services.summarization import (
    chunk_transcript,
    clean_transcript_text,
    estimate_tokens,
)


def _sample_nlp_lecture() -> TranscriptItem:
    segments = [
        TranscriptSegment(text="[Music]", start=0.0, duration=4.0),
        TranscriptSegment(
            text=">> Welcome to Lecture 1 on Natural Language Processing &amp; text pipelines.",
            start=4.0,
            duration=8.0,
        ),
        TranscriptSegment(
            text="Today we&#39;ll cover tokenization,   stemming,\nand lemmatization in detail.",
            start=12.0,
            duration=10.0,
        ),
        TranscriptSegment(
            text="Tokenization splits raw sentences into smaller units called tokens such as words or subwords.",
            start=22.0,
            duration=12.0,
        ),
        TranscriptSegment(
            text="[Applause]   Subword tokenizers like BPE handle rare words much better than simple whitespace splitting.",
            start=34.0,
            duration=11.0,
        ),
        TranscriptSegment(
            text="Next, word embeddings map each token to a dense vector so semantically similar words sit close together.",
            start=45.0,
            duration=12.0,
        ),
        TranscriptSegment(
            text="Finally, the attention mechanism lets transformers weigh every token in the context window dynamically.",
            start=57.0,
            duration=13.0,
        ),
    ]
    return TranscriptItem(
        video_id="nlp_lec_01",
        title="Introduction to NLP | Lecture 1",
        transcript=" ".join(s.text for s in segments),
        segments=segments,
        language="en",
        is_generated=False,
    )


class TestSummarizationStage1(unittest.TestCase):
    def test_clean_transcript_text_removes_noise_and_normalizes_whitespace(self) -> None:
        raw = "  >> [Music]  Hello   NLP &amp;   we&#39;re\n\nlearning♪  (applause)  "
        self.assertEqual(clean_transcript_text(raw), "Hello NLP & we're learning")

    def test_estimate_tokens_handles_empty_and_text(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)
        self.assertGreater(estimate_tokens("Natural Language Processing"), 0)

    def test_chunk_transcript_preserves_order_and_timestamps(self) -> None:
        lecture = _sample_nlp_lecture()
        result = chunk_transcript(lecture, max_tokens=60, overlap_tokens=15)

        self.assertEqual(result.video_id, "nlp_lec_01")
        self.assertEqual(result.title, "Introduction to NLP | Lecture 1")
        self.assertEqual(result.language, "en")
        self.assertEqual(result.total_chunks, len(result.chunks))
        self.assertGreater(result.total_chunks, 1)

        # Noise tags should be stripped from cleaned text and chunks.
        self.assertNotIn("[Music]", result.cleaned_text)
        self.assertNotIn("[Applause]", result.cleaned_text)
        self.assertNotIn(">>", result.cleaned_text)
        self.assertIn("we'll cover tokenization", result.cleaned_text)

        # Lecture order and token limits should hold for every chunk.
        prev_start = -1.0
        for idx, chunk in enumerate(result.chunks):
            self.assertEqual(chunk.index, idx)
            self.assertLessEqual(chunk.token_count, 60)
            self.assertIsNotNone(chunk.start_time)
            self.assertIsNotNone(chunk.end_time)
            assert chunk.start_time is not None and chunk.end_time is not None
            self.assertGreaterEqual(chunk.start_time, prev_start)
            self.assertLessEqual(chunk.start_time, chunk.end_time)
            prev_start = chunk.start_time

        # First chunk starts with intro, last chunk ends with attention/transformers.
        self.assertIn("Welcome to Lecture 1", result.chunks[0].text)
        self.assertIn("attention mechanism", result.chunks[-1].text)

    def test_chunk_transcript_preserves_overlap_context(self) -> None:
        lecture = _sample_nlp_lecture()
        result = chunk_transcript(lecture, max_tokens=65, overlap_tokens=25)
        self.assertGreater(result.total_chunks, 1)

        # Adjacent chunks should share at least one segment boundary phrase.
        first_chunk = result.chunks[0].text
        second_chunk = result.chunks[1].text
        shared_tokens = set(first_chunk.split()) & set(second_chunk.split())
        self.assertGreater(len(shared_tokens), 3)

    def test_chunk_transcript_plain_text_fallback(self) -> None:
        lecture = _sample_nlp_lecture()
        plain_only = TranscriptItem(
            video_id=lecture.video_id,
            title=lecture.title,
            transcript=lecture.transcript,
            segments=[],
            language="en",
        )
        result = chunk_transcript(plain_only, max_tokens=60, overlap_tokens=10)
        self.assertGreater(result.total_chunks, 1)
        self.assertIsNone(result.chunks[0].start_time)
        self.assertIsNone(result.chunks[0].end_time)
        self.assertEqual(result.chunks[0].segment_count, 0)
        self.assertIn("Welcome to Lecture 1", result.chunks[0].text)
        self.assertIn("attention mechanism", result.chunks[-1].text)

    def test_chunk_transcript_rejects_errored_or_empty_input(self) -> None:
        errored = TranscriptItem(video_id="bad_1", error="TranscriptsDisabled")
        with self.assertRaises(ValueError):
            chunk_transcript(errored)

        empty = TranscriptItem(video_id="empty_1", transcript="[Music]  \n  ", segments=[])
        with self.assertRaises(ValueError):
            chunk_transcript(empty)

    def test_chunk_transcript_validates_token_params(self) -> None:
        lecture = _sample_nlp_lecture()
        with self.assertRaises(ValueError):
            chunk_transcript(lecture, max_tokens=0)
        with self.assertRaises(ValueError):
            chunk_transcript(lecture, max_tokens=100, overlap_tokens=100)
        with self.assertRaises(ValueError):
            chunk_transcript(lecture, max_tokens=100, overlap_tokens=-1)


if __name__ == "__main__":
    unittest.main()
