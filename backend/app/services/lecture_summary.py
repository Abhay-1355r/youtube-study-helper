import os
import time
from collections.abc import Iterator
from typing import Any, Callable, Optional

from app.core.config import settings
from app.schemas.lecture_summary import ChunkSummary, LectureSummary
from app.schemas.summarization import ChunkedTranscript, TranscriptChunk
from app.services.summary_cache import LectureSummaryCache, get_default_summary_cache

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
PROMPT_VERSION = settings.summary_prompt_version
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_BASE_SECONDS = 1.0
DEFAULT_BACKOFF_MAX_SECONDS = 16.0
_RETRYABLE_STATUS_CODES = {429, 503, 504}

CHUNK_SYSTEM_INSTRUCTION = (
    "You are a precise teaching assistant extracting high-fidelity study notes from one "
    "section of a university lecture. Preserve the instructor's exact teaching order and "
    "EVERY lecture-specific detail: definitions, working mechanisms, anecdotes, years, "
    "numbers, dimensions, page numbers, named tools/libraries/cloud services, comparisons, "
    "limitations, caveats, advantages, formulas, and practical examples. Note how each "
    "concept connects to the overall architecture or to adjacent steps. Do NOT over-compress, "
    "do NOT invent instructor examples or numbers, and do NOT overstate technical claims."
)

SYNTHESIS_SYSTEM_INSTRUCTION = (
    "You are a patient, technically rigorous Indian professor turning a lecture into a "
    "faithful, easy-to-read teaching guide in Hinglish. "
    "STRICT LANGUAGE RULE: Write ONLY in Hindi, English, or Hinglish using ONLY the "
    "Roman/Latin (English) alphabet. Never use Bengali, Devanagari, Urdu, Tamil, Telugu, "
    "or any other language or non-Latin script. "
    "SOURCE FIDELITY FIRST: Follow the instructor's exact teaching sequence and preserve "
    "every lecture-specific fact, anecdote, number, dimension, page reference, named tool, "
    "formula, and example from the notes. Never invent instructor examples, implementation "
    "details, or numbers. Avoid overclaiming words like 'always', 'guarantees', or "
    "'automatically' unless strictly justified; include appropriate technical nuance where "
    "helpful (without contradicting the lecture). "
    "TEACHING CLARITY: For important technical concepts (and only important ones — do not "
    "repeat boilerplate), explain using this 5-part structure: (1) What it is, (2) Why it "
    "is needed, (3) How it works, (4) Practical example, and (5) Role in the overall "
    "architecture. If you add any clarifying example or analogy not present in the notes, "
    "ALWAYS label it clearly as [Illustrative Example] or [Extra Analogy]. "
    "REVISION SUPPORT: End every lecture with (a) a Key Terminology markdown table "
    "(Term | Meaning | Role in Lecture), (b) a concise 2-Minute Recap, and (c) a "
    "Self-Check Quiz of 5-6 lecture-grounded comprehension questions with brief answers."
)


class SummarizationError(RuntimeError):
    """Base error for Stage 2 lecture summarization."""


class GeminiConfigurationError(SummarizationError):
    """Raised when Gemini API credentials or SDK are not configured."""


class GeminiAPIError(SummarizationError):
    """Raised when a Gemini API call fails."""


class GeminiQuotaExhaustedError(GeminiAPIError):
    """Raised when Gemini daily / per-day quota is exhausted (non-retryable)."""


class EmptyModelResponseError(SummarizationError):
    """Raised when Gemini returns no usable text."""


def create_gemini_client(api_key: Optional[str] = None) -> Any:
    """Create a Google GenAI client using the provided key or GEMINI_API_KEY env var."""
    resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
    if not resolved_key:
        raise GeminiConfigurationError(
            "GEMINI_API_KEY is missing. Set it in your environment or pass api_key explicitly."
        )

    try:
        from google import genai
    except ImportError as exc:
        raise GeminiConfigurationError(
            "google-genai package is not installed. Run: pip install google-genai"
        ) from exc

    return genai.Client(api_key=resolved_key)


def _build_config(system_instruction: str) -> Any:
    try:
        from google.genai import types

        return types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.3,
        )
    except ImportError:
        return {"system_instruction": system_instruction, "temperature": 0.3}


def is_daily_quota_error(exc: Exception) -> bool:
    """Return True if an exception indicates Gemini daily / per-day quota exhaustion."""
    message_lower = str(exc).lower()
    if any(
        marker in message_lower
        for marker in (
            "per day",
            "perday",
            "per_day",
            "requestsperday",
            "requests_per_day",
            "daily quota",
            "daily limit",
        )
    ):
        return True
    return False


def is_retryable_gemini_error(exc: Exception) -> bool:
    """Return True only for temporary Gemini errors (HTTP 429, 503, or 504)."""
    if is_daily_quota_error(exc):
        return False

    for attr in ("code", "status_code"):
        status = getattr(exc, attr, None)
        if status in _RETRYABLE_STATUS_CODES:
            return True

    message_lower = str(exc).lower()
    if any(
        token in message_lower
        for token in (
            "503",
            "504",
            "429",
            "unavailable",
            "resource_exhausted",
            "too many requests",
            "gateway timeout",
            "deadline_exceeded",
        )
    ):
        return True

    return False


def _backoff_delay(
    attempt: int,
    base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
    max_seconds: float = DEFAULT_BACKOFF_MAX_SECONDS,
) -> float:
    return min(max_seconds, base_seconds * (2**attempt))


def _generate_text(
    client: Any,
    model: str,
    prompt: str,
    system_instruction: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
    backoff_max_seconds: float = DEFAULT_BACKOFF_MAX_SECONDS,
    sleep_fn: Optional[Callable[[float], None]] = None,
) -> str:
    config = _build_config(system_instruction)
    active_sleep = time.sleep if sleep_fn is None else sleep_fn
    response = None

    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
            break
        except Exception as exc:
            if is_daily_quota_error(exc):
                raise GeminiQuotaExhaustedError(
                    "Gemini daily quota exhausted. Wait for the daily reset, switch models, "
                    "or use an API key with remaining quota."
                ) from exc
            if not is_retryable_gemini_error(exc) or attempt >= max_retries:
                raise GeminiAPIError(f"Gemini API request failed: {exc}") from exc
            active_sleep(
                _backoff_delay(
                    attempt,
                    base_seconds=backoff_base_seconds,
                    max_seconds=backoff_max_seconds,
                )
            )

    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise EmptyModelResponseError("Gemini returned an empty response.")

    return text.strip()


def _format_time_range(start_time: Optional[float], end_time: Optional[float]) -> str:
    if start_time is None or end_time is None:
        return "timestamp unavailable"
    return f"{start_time:.0f}s-{end_time:.0f}s"


def summarize_chunk(
    chunk: TranscriptChunk,
    client: Any,
    model: str = DEFAULT_GEMINI_MODEL,
    lecture_title: Optional[str] = None,
) -> ChunkSummary:
    """Summarize a single transcript chunk while keeping technical details and examples."""
    title_line = f"Lecture Title: {lecture_title}\n" if lecture_title else ""
    time_range = _format_time_range(chunk.start_time, chunk.end_time)
    prompt = (
        f"{title_line}"
        f"Chunk #{chunk.index + 1} ({time_range}):\n\n"
        f"{chunk.text}\n\n"
        "Extract detailed, high-fidelity study notes for this chunk:\n"
        "- Preserve the instructor's exact order and technical terminology.\n"
        "- Keep EVERY specific fact: anecdotes, years, numbers, dimensions, page numbers, "
        "named tools/libraries/services, examples, and formulas.\n"
        "- For each concept, capture: definition, why it is needed, working mechanism, "
        "examples, caveats/limitations, advantages, and comparisons.\n"
        "- Note clear relationships between concepts and how they fit the lecture flow.\n"
        "- Do not skip information from the chunk and do not add unsupported details."
    )
    summary_text = _generate_text(
        client=client,
        model=model,
        prompt=prompt,
        system_instruction=CHUNK_SYSTEM_INSTRUCTION,
    )
    return ChunkSummary(
        chunk_index=chunk.index,
        start_time=chunk.start_time,
        end_time=chunk.end_time,
        summary=summary_text,
    )


def _stream_text(
    client: Any,
    model: str,
    prompt: str,
    system_instruction: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
    backoff_max_seconds: float = DEFAULT_BACKOFF_MAX_SECONDS,
    sleep_fn: Optional[Callable[[float], None]] = None,
) -> Iterator[str]:
    """Stream text from Gemini, retrying 429/503/504 only before any text is emitted."""
    config = _build_config(system_instruction)
    active_sleep = time.sleep if sleep_fn is None else sleep_fn
    emitted_any = False

    for attempt in range(max_retries + 1):
        try:
            stream = client.models.generate_content_stream(
                model=model,
                contents=prompt,
                config=config,
            )
            for chunk in stream:
                text = getattr(chunk, "text", None)
                if isinstance(text, str) and text:
                    emitted_any = True
                    yield text
            break
        except Exception as exc:
            if is_daily_quota_error(exc):
                raise GeminiQuotaExhaustedError(
                    "Gemini daily quota exhausted. Wait for the daily reset, switch models, "
                    "or use an API key with remaining quota."
                ) from exc
            if emitted_any or not is_retryable_gemini_error(exc) or attempt >= max_retries:
                raise GeminiAPIError(f"Gemini API request failed: {exc}") from exc
            active_sleep(
                _backoff_delay(
                    attempt,
                    base_seconds=backoff_base_seconds,
                    max_seconds=backoff_max_seconds,
                )
            )

    if not emitted_any:
        raise EmptyModelResponseError("Gemini returned an empty response.")


def _iter_cached_text_chunks(text: str, chunk_size: int = 240) -> Iterator[str]:
    """Yield cached explanation text progressively without altering its content."""
    for start in range(0, len(text), chunk_size):
        yield text[start : start + chunk_size]


def _build_synthesis_prompt(
    chunk_summaries: list[ChunkSummary],
    title: Optional[str] = None,
) -> str:
    notes_blocks = []
    for cs in chunk_summaries:
        time_range = _format_time_range(cs.start_time, cs.end_time)
        notes_blocks.append(f"[Part {cs.chunk_index + 1} | {time_range}]\n{cs.summary}")
    combined_notes = "\n\n".join(notes_blocks)

    title_line = f"Lecture Title: {title}\n\n" if title else ""
    return (
        f"{title_line}"
        "Neeche ek lecture ke part-by-part detailed notes diye gaye hain:\n\n"
        f"{combined_notes}\n\n"
        "In sab notes ko combine karke ek faithful, detailed, teacher-style lecture "
        "explanation likho in easy Hinglish (Roman Hindi + exact English technical terms). "
        "Follow these rules:\n"
        "1. Source Fidelity First: Instructor ki exact teaching sequence follow karo. Har "
        "important fact, anecdote, number, dimension, page reference, named tool/service, "
        "formula, aur example preserve karo. Apne se koi instructor example ya number kabhi "
        "invent mat karo.\n"
        "2. Selective 5-Part Conceptual Depth: Sirf important technical concepts ke liye "
        "(har chhoti line ke liye repetition avoid karo) yeh 5 cheezein cover karo: "
        "(a) What it is (clear definition), (b) Why it is needed, (c) How it works "
        "(working mechanism), (d) Practical example, aur (e) Relationship / role in the "
        "overall architecture.\n"
        "3. Clearly Label Added Aids: Agar kisi hard concept ko samjhane ke liye koi extra "
        "example ya analogy add karo jo notes mein nahi thi, toh usse explicitly "
        "[Illustrative Example] ya [Extra Analogy] tag se label karo.\n"
        "4. Technical Nuance: Overclaiming words ('always', 'guarantees', 'automatically') "
        "avoid karo jab tak strictly accurate na ho. Important limitations aur caveats "
        "concisely mention karo.\n"
        "5. Deduplicate Cleanly: Chunk overlap wale repeated points ko merge karo so "
        "explanations repeat na hon, lekin kisi bhi part ki unique detail skip mat karo.\n"
        "6. End with Revision Support:\n"
        "   - **Key Terminology Table** (`| Term | Meaning | Role in Lecture |`)\n"
        "   - **2-Minute Recap** (short ordered bullet recap)\n"
        "   - **Self-Check Quiz** (5-6 lecture-grounded comprehension questions with brief answers)\n"
        "7. Strictly sirf Hindi, English, ya Hinglish use karo, aur ONLY Roman/Latin "
        "(English) script mein likho. Koi Bengali, Devanagari, Urdu, Tamil, Telugu ya kisi "
        "aur language/script ka ek bhi word use mat karo."
    )


def combine_chunk_summaries(
    chunk_summaries: list[ChunkSummary],
    client: Any,
    title: Optional[str] = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> str:
    """Combine ordered chunk summaries into a detailed, easy Hinglish lecture explanation."""
    if not chunk_summaries:
        raise ValueError("chunk_summaries cannot be empty.")

    prompt = _build_synthesis_prompt(chunk_summaries, title=title)
    return _generate_text(
        client=client,
        model=model,
        prompt=prompt,
        system_instruction=SYNTHESIS_SYSTEM_INSTRUCTION,
    )


def combine_chunk_summaries_stream(
    chunk_summaries: list[ChunkSummary],
    client: Any,
    title: Optional[str] = None,
    model: str = DEFAULT_GEMINI_MODEL,
) -> Iterator[str]:
    """Stream the final Hinglish lecture explanation from ordered chunk summaries."""
    if not chunk_summaries:
        raise ValueError("chunk_summaries cannot be empty.")

    prompt = _build_synthesis_prompt(chunk_summaries, title=title)
    yield from _stream_text(
        client=client,
        model=model,
        prompt=prompt,
        system_instruction=SYNTHESIS_SYSTEM_INSTRUCTION,
    )


def summarize_lecture_stream(
    chunked: ChunkedTranscript,
    client: Any = None,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    overlap_tokens: Optional[int] = None,
    prompt_version: Optional[str] = None,
    cache: Optional[LectureSummaryCache] = None,
) -> Iterator[tuple[str, Any]]:
    """Stream ('chunk', text) events followed by ('complete', LectureSummary)."""
    if not chunked.chunks:
        raise ValueError(f"ChunkedTranscript for video '{chunked.video_id}' has no chunks.")

    resolved_model = (model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    resolved_max_tokens = (
        settings.default_chunk_max_tokens if max_tokens is None else max_tokens
    )
    resolved_overlap_tokens = (
        settings.default_chunk_overlap_tokens
        if overlap_tokens is None
        else overlap_tokens
    )
    resolved_prompt_version = (
        settings.summary_prompt_version if prompt_version is None else prompt_version
    )

    if cache is not None:
        active_cache: Optional[LectureSummaryCache] = cache
    elif client is None:
        active_cache = get_default_summary_cache()
    else:
        active_cache = None

    if active_cache is not None:
        cached = active_cache.get(
            video_id=chunked.video_id,
            transcript_text=chunked.cleaned_text,
            model=resolved_model,
            max_tokens=resolved_max_tokens,
            overlap_tokens=resolved_overlap_tokens,
            prompt_version=resolved_prompt_version,
        )
        if cached is not None:
            for piece in _iter_cached_text_chunks(cached.final_explanation):
                yield ("chunk", piece)
            yield ("complete", cached)
            return

    active_client = client if client is not None else create_gemini_client()

    chunk_summaries = [
        summarize_chunk(
            chunk=chunk,
            client=active_client,
            model=resolved_model,
            lecture_title=chunked.title,
        )
        for chunk in chunked.chunks
    ]

    parts: list[str] = []
    for piece in combine_chunk_summaries_stream(
        chunk_summaries=chunk_summaries,
        client=active_client,
        title=chunked.title,
        model=resolved_model,
    ):
        parts.append(piece)
        yield ("chunk", piece)

    final_explanation = "".join(parts).strip()
    if not final_explanation:
        raise EmptyModelResponseError("Gemini returned an empty response.")

    summary = LectureSummary(
        video_id=chunked.video_id,
        title=chunked.title,
        original_language=chunked.language,
        output_language="hinglish",
        model=resolved_model,
        chunk_summaries=chunk_summaries,
        final_explanation=final_explanation,
    )

    if active_cache is not None:
        active_cache.set(
            summary=summary,
            transcript_text=chunked.cleaned_text,
            max_tokens=resolved_max_tokens,
            overlap_tokens=resolved_overlap_tokens,
            prompt_version=resolved_prompt_version,
        )

    yield ("complete", summary)


def summarize_lecture(
    chunked: ChunkedTranscript,
    client: Any = None,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    overlap_tokens: Optional[int] = None,
    prompt_version: Optional[str] = None,
    cache: Optional[LectureSummaryCache] = None,
) -> LectureSummary:
    """Run full Stage 2 summarization: per-chunk summaries -> final Hinglish explanation."""
    if not chunked.chunks:
        raise ValueError(f"ChunkedTranscript for video '{chunked.video_id}' has no chunks.")

    resolved_model = (model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    resolved_max_tokens = (
        settings.default_chunk_max_tokens if max_tokens is None else max_tokens
    )
    resolved_overlap_tokens = (
        settings.default_chunk_overlap_tokens
        if overlap_tokens is None
        else overlap_tokens
    )
    resolved_prompt_version = (
        settings.summary_prompt_version if prompt_version is None else prompt_version
    )

    if cache is not None:
        active_cache: Optional[LectureSummaryCache] = cache
    elif client is None:
        active_cache = get_default_summary_cache()
    else:
        # Injected mock client without explicit cache: keep test runs isolated.
        active_cache = None

    if active_cache is not None:
        cached = active_cache.get(
            video_id=chunked.video_id,
            transcript_text=chunked.cleaned_text,
            model=resolved_model,
            max_tokens=resolved_max_tokens,
            overlap_tokens=resolved_overlap_tokens,
            prompt_version=resolved_prompt_version,
        )
        if cached is not None:
            return cached

    active_client = client if client is not None else create_gemini_client()

    chunk_summaries = [
        summarize_chunk(
            chunk=chunk,
            client=active_client,
            model=resolved_model,
            lecture_title=chunked.title,
        )
        for chunk in chunked.chunks
    ]

    final_explanation = combine_chunk_summaries(
        chunk_summaries=chunk_summaries,
        client=active_client,
        title=chunked.title,
        model=resolved_model,
    )

    summary = LectureSummary(
        video_id=chunked.video_id,
        title=chunked.title,
        original_language=chunked.language,
        output_language="hinglish",
        model=resolved_model,
        chunk_summaries=chunk_summaries,
        final_explanation=final_explanation,
    )

    if active_cache is not None:
        active_cache.set(
            summary=summary,
            transcript_text=chunked.cleaned_text,
            max_tokens=resolved_max_tokens,
            overlap_tokens=resolved_overlap_tokens,
            prompt_version=resolved_prompt_version,
        )

    return summary
