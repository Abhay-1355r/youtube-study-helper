import os
import time
from pathlib import Path

from dotenv import load_dotenv

from app.schemas.transcript import TranscriptItem, TranscriptSegment
from app.services.lecture_summary import summarize_lecture
from app.services.summarization import chunk_transcript

OUTPUT_PATH = Path(__file__).resolve().parent / "sample_hinglish_summary.txt"


def build_sample_nlp_lecture() -> TranscriptItem:
    segments = [
        TranscriptSegment(text="[Music]", start=0.0, duration=3.0),
        TranscriptSegment(
            text=">> Welcome to Lecture 1 on Natural Language Processing. Today we'll understand how raw text becomes numbers that a machine learning model can learn from.",
            start=3.0,
            duration=12.0,
        ),
        TranscriptSegment(
            text="The first step in almost every NLP pipeline is text cleaning: lowercasing, removing HTML tags like &amp; or extra punctuation, and stripping noise.",
            start=15.0,
            duration=13.0,
        ),
        TranscriptSegment(
            text="Next comes tokenization. Tokenization breaks a sentence into smaller units called tokens. For example, 'playing football' splits into ['playing', 'football'], or with subword tokenizers like BPE into smaller reusable pieces so rare words don't become unknown tokens.",
            start=28.0,
            duration=16.0,
        ),
        TranscriptSegment(
            text="After tokenization we normalize words using stemming or lemmatization. Stemming chops suffixes crudely (like 'studies' to 'studi'), while lemmatization uses vocabulary and grammar to return the true dictionary base form (like 'better' to 'good').",
            start=44.0,
            duration=17.0,
        ),
        TranscriptSegment(
            text="Then we convert tokens into numbers. Bag of Words counts word occurrences, and TF-IDF weights words that are frequent in one document but rare across the whole corpus. However, neither method captures word order or deep meaning.",
            start=61.0,
            duration=16.0,
        ),
        TranscriptSegment(
            text="Word embeddings like Word2Vec solve that by mapping each word to a dense vector where semantically similar words sit close together—famously, king minus man plus woman is close to queen.",
            start=77.0,
            duration=15.0,
        ),
        TranscriptSegment(
            text="Finally, modern Transformers use the self-attention mechanism so every token can dynamically focus on the most relevant other tokens in the sentence, capturing long-range context far better than older RNNs.",
            start=92.0,
            duration=16.0,
        ),
    ]
    return TranscriptItem(
        video_id="nlp_lec_01",
        title="Introduction to NLP | Text Preprocessing to Transformers",
        transcript=" ".join(s.text for s in segments),
        segments=segments,
        language="en",
        is_generated=False,
    )


def main() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=env_path)

    if not os.getenv("GEMINI_API_KEY", "").strip():
        raise RuntimeError("GEMINI_API_KEY not found in .env")

    lecture = build_sample_nlp_lecture()

    start = time.perf_counter()
    chunked = chunk_transcript(lecture, max_tokens=180, overlap_tokens=30)
    summary = summarize_lecture(chunked)
    elapsed = time.perf_counter() - start

    OUTPUT_PATH.write_text(summary.final_explanation, encoding="utf-8")

    print(f"Execution time : {elapsed:.2f}s")
    print(f"Chunks         : {chunked.total_chunks}")
    print(f"Output length  : {len(summary.final_explanation)} chars")
    print(f"Saved to       : {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
