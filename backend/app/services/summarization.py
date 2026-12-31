import html
import math
import re
from dataclasses import dataclass
from typing import Optional

from app.core.config import settings
from app.schemas.summarization import ChunkedTranscript, TranscriptChunk
from app.schemas.transcript import TranscriptItem

DEFAULT_MAX_TOKENS = settings.default_chunk_max_tokens
DEFAULT_OVERLAP_TOKENS = settings.default_chunk_overlap_tokens

# Common non-speech caption tags such as [Music], (applause), etc.
_NOISE_TAG_RE = re.compile(
    r"[\[\(]\s*(?:music|applause|laughter|laughing|cheering|silence|inaudible|sighs?|groans?|coughs?|clears throat|background noise)\s*[\]\)]",
    re.IGNORECASE,
)
_SYMBOL_NOISE_RE = re.compile(r"[♪♫]+|>>+")
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class _CleanSegment:
    text: str
    start: Optional[float]
    end: Optional[float]
    tokens: int


def clean_transcript_text(text: str) -> str:
    """Remove common transcript noise markers and normalize whitespace."""
    if not text:
        return ""
    cleaned = html.unescape(text)
    cleaned = _NOISE_TAG_RE.sub(" ", cleaned)
    cleaned = _SYMBOL_NOISE_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def estimate_tokens(text: str) -> int:
    """Estimate token count using the standard ~4 characters per token heuristic."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _split_oversized_text(text: str, max_tokens: int) -> list[str]:
    """Split text exceeding max_tokens along sentence boundaries, then words."""
    max_chars = max(1, max_tokens * 4)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if not sentences:
        sentences = [text]

    pieces: list[str] = []
    current = ""

    for sentence in sentences:
        if len(sentence) <= max_chars:
            candidate = f"{current} {sentence}".strip() if current else sentence
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    pieces.append(current)
                current = sentence
            continue

        if current:
            pieces.append(current)
            current = ""

        # Sentence itself is oversized; fall back to word splitting.
        words = sentence.split()
        word_buf = ""
        for word in words:
            if len(word) > max_chars:
                if word_buf:
                    pieces.append(word_buf)
                    word_buf = ""
                for i in range(0, len(word), max_chars):
                    pieces.append(word[i : i + max_chars])
                continue
            candidate = f"{word_buf} {word}".strip() if word_buf else word
            if len(candidate) <= max_chars:
                word_buf = candidate
            else:
                if word_buf:
                    pieces.append(word_buf)
                word_buf = word
        if word_buf:
            current = word_buf

    if current:
        pieces.append(current)

    return pieces


def _build_clean_segments(item: TranscriptItem, max_tokens: int) -> list[_CleanSegment]:
    """Convert TranscriptItem segments (or plain text fallback) into clean units."""
    units: list[_CleanSegment] = []

    if item.segments:
        for seg in item.segments:
            cleaned = clean_transcript_text(seg.text)
            if not cleaned:
                continue
            end_time = seg.start + max(0.0, seg.duration)
            tokens = estimate_tokens(cleaned)
            if tokens <= max_tokens:
                units.append(_CleanSegment(text=cleaned, start=seg.start, end=end_time, tokens=tokens))
            else:
                for piece in _split_oversized_text(cleaned, max_tokens):
                    units.append(
                        _CleanSegment(
                            text=piece,
                            start=seg.start,
                            end=end_time,
                            tokens=estimate_tokens(piece),
                        )
                    )
        return units

    cleaned_full = clean_transcript_text(item.transcript or "")
    if not cleaned_full:
        return []

    for piece in _split_oversized_text(cleaned_full, max_tokens):
        units.append(_CleanSegment(text=piece, start=None, end=None, tokens=estimate_tokens(piece)))
    return units


def _select_overlap(units: list[_CleanSegment], overlap_tokens: int) -> list[_CleanSegment]:
    """Pick trailing segments up to overlap_tokens to preserve cross-chunk context."""
    if overlap_tokens <= 0 or not units:
        return []

    overlap: list[_CleanSegment] = []
    running_tokens = 0
    for unit in reversed(units):
        if running_tokens + unit.tokens > overlap_tokens and overlap:
            break
        if unit.tokens > overlap_tokens:
            break
        overlap.append(unit)
        running_tokens += unit.tokens
        if running_tokens >= overlap_tokens:
            break
    overlap.reverse()
    return overlap


def _finalize_chunk(index: int, units: list[_CleanSegment]) -> TranscriptChunk:
    text = " ".join(u.text for u in units)
    starts = [u.start for u in units if u.start is not None]
    ends = [u.end for u in units if u.end is not None]
    return TranscriptChunk(
        index=index,
        text=text,
        token_count=estimate_tokens(text),
        start_time=min(starts) if starts else None,
        end_time=max(ends) if ends else None,
        segment_count=len(units) if starts else 0,
    )


def chunk_transcript(
    item: TranscriptItem,
    max_tokens: Optional[int] = None,
    overlap_tokens: Optional[int] = None,
) -> ChunkedTranscript:
    """Clean and split a TranscriptItem into ordered, token-aware chunks."""
    resolved_max_tokens = (
        settings.default_chunk_max_tokens if max_tokens is None else max_tokens
    )
    resolved_overlap_tokens = (
        settings.default_chunk_overlap_tokens
        if overlap_tokens is None
        else overlap_tokens
    )
    if resolved_max_tokens <= 0:
        raise ValueError("max_tokens must be greater than 0.")
    if resolved_overlap_tokens < 0 or resolved_overlap_tokens >= resolved_max_tokens:
        raise ValueError("overlap_tokens must be >= 0 and less than max_tokens.")
    if item.error:
        raise ValueError(f"Cannot chunk transcript with error: {item.error}")

    units = _build_clean_segments(item, max_tokens=resolved_max_tokens)
    if not units:
        raise ValueError(f"Transcript for video '{item.video_id}' has no usable text.")

    cleaned_text = " ".join(u.text for u in units)
    chunks: list[TranscriptChunk] = []
    current_units: list[_CleanSegment] = []
    current_text = ""

    for unit in units:
        candidate_text = f"{current_text} {unit.text}".strip() if current_text else unit.text
        if current_units and estimate_tokens(candidate_text) > resolved_max_tokens:
            chunks.append(_finalize_chunk(len(chunks), current_units))
            overlap = _select_overlap(current_units, resolved_overlap_tokens)
            overlap_text = " ".join(u.text for u in overlap)
            if (
                overlap
                and estimate_tokens(f"{overlap_text} {unit.text}".strip()) <= resolved_max_tokens
            ):
                current_units = [*overlap, unit]
                current_text = f"{overlap_text} {unit.text}".strip()
            else:
                current_units = [unit]
                current_text = unit.text
        else:
            current_units.append(unit)
            current_text = candidate_text

    if current_units:
        chunks.append(_finalize_chunk(len(chunks), current_units))

    return ChunkedTranscript(
        video_id=item.video_id,
        title=item.title,
        language=item.language,
        cleaned_text=cleaned_text,
        total_tokens=estimate_tokens(cleaned_text),
        total_chunks=len(chunks),
        chunks=chunks,
    )
