import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api import _errors as ytt_errors

from app.schemas.transcript import TranscriptItem, TranscriptSegment
from app.services.youtube import extract_video_links

DEFAULT_PREFERRED_LANGUAGES = ["en", "hi"]

CATEGORY_DISABLED = "Transcript disabled/unavailable"
CATEGORY_LANGUAGE = "Requested language unavailable"
CATEGORY_VIDEO_UNAVAILABLE = "Video unavailable/private"
CATEGORY_TIMEOUT = "Network timeout"
CATEGORY_RATE_LIMIT = "Rate limiting (HTTP 429)"
CATEGORY_OTHER = "Other errors"

ALL_CATEGORIES = [
    CATEGORY_DISABLED,
    CATEGORY_LANGUAGE,
    CATEGORY_VIDEO_UNAVAILABLE,
    CATEGORY_TIMEOUT,
    CATEGORY_RATE_LIMIT,
    CATEGORY_OTHER,
]


@dataclass
class FetchFailure:
    video_id: str
    title: Optional[str]
    exception_type: str
    error_message: str
    category: str


@dataclass
class FetchResult:
    item: TranscriptItem
    failure: Optional[FetchFailure] = None
    original_language: Optional[str] = None
    output_language: Optional[str] = None
    is_generated: Optional[bool] = None
    is_translated: bool = False
    selection_source: Optional[str] = None  # "preferred" | "translated" | "fallback"


def classify_error(exc: Exception) -> str:
    """Map a transcript extraction exception to a diagnostic category."""
    message_lower = str(exc).lower()

    if isinstance(exc, ytt_errors.TranscriptsDisabled):
        return CATEGORY_DISABLED

    if isinstance(
        exc,
        (ytt_errors.NoTranscriptFound, ytt_errors.TranslationLanguageNotAvailable),
    ):
        return CATEGORY_LANGUAGE

    if isinstance(
        exc,
        (
            ytt_errors.VideoUnavailable,
            ytt_errors.VideoUnplayable,
            ytt_errors.AgeRestricted,
            ytt_errors.InvalidVideoId,
        ),
    ):
        return CATEGORY_VIDEO_UNAVAILABLE

    if isinstance(exc, (ytt_errors.IpBlocked, ytt_errors.RequestBlocked)):
        return CATEGORY_RATE_LIMIT
    if "429" in message_lower or "too many requests" in message_lower:
        return CATEGORY_RATE_LIMIT

    if isinstance(exc, TimeoutError) or "timeout" in message_lower or "timed out" in message_lower:
        return CATEGORY_TIMEOUT

    return CATEGORY_OTHER


def _resolve_languages(languages: Optional[list[str]]) -> list[str]:
    if languages:
        cleaned = [lang.strip() for lang in languages if lang and lang.strip()]
        if cleaned:
            return cleaned
    return list(DEFAULT_PREFERRED_LANGUAGES)


def _select_transcript_with_fallback(
    transcript_list,
    preferred_languages: list[str],
    allow_translation: bool = True,
):
    """Select the best usable transcript: preferred -> translated -> any available."""
    # 1. Try preferred languages in exact priority order.
    for lang in preferred_languages:
        try:
            transcript = transcript_list.find_transcript([lang])
            return transcript, transcript.language_code, transcript.language_code, False, "preferred"
        except ytt_errors.NoTranscriptFound:
            continue

    available = list(transcript_list)
    if not available:
        raise ytt_errors.NoTranscriptFound(
            transcript_list.video_id,
            preferred_languages,
            transcript_list,
        )

    # Sort manual transcripts ahead of auto-generated ones.
    ordered = sorted(available, key=lambda t: bool(t.is_generated))

    # 2. Try YouTube transcript translation into a preferred language if allowed.
    if allow_translation:
        for candidate in ordered:
            if not candidate.is_translatable:
                continue
            for target_lang in preferred_languages:
                try:
                    translated = candidate.translate(target_lang)
                    return (
                        translated,
                        candidate.language_code,
                        target_lang,
                        True,
                        "translated",
                    )
                except ytt_errors.TranslationLanguageNotAvailable:
                    continue

    # 3. Fall back to any other available transcript (manual before auto-generated).
    fallback = ordered[0]
    return (
        fallback,
        fallback.language_code,
        fallback.language_code,
        False,
        "fallback",
    )


def get_video_metadata(playlist_or_video_url: str) -> list[dict[str, Optional[str]]]:
    """Extract video IDs and titles from a YouTube video or playlist URL."""
    result = extract_video_links(playlist_or_video_url)
    return [{"video_id": v.video_id, "title": v.title} for v in result.videos]


def fetch_transcript(
    video: dict[str, Optional[str]],
    languages: Optional[list[str]] = None,
    allow_translation: bool = True,
) -> FetchResult:
    """Fetch plain text and timestamped segments using language fallback."""
    video_id = video["video_id"] or ""
    title = video.get("title")
    preferred_languages = _resolve_languages(languages)

    try:
        transcript_list = YouTubeTranscriptApi().list(video_id)
        (
            selected,
            original_language,
            output_language,
            is_translated,
            selection_source,
        ) = _select_transcript_with_fallback(
            transcript_list,
            preferred_languages,
            allow_translation=allow_translation,
        )
        is_generated = bool(selected.is_generated)
        fetched = selected.fetch()

        segments = [
            TranscriptSegment(
                text=snippet.text,
                start=snippet.start,
                duration=snippet.duration,
            )
            for snippet in fetched
        ]
        full_text = " ".join(s.text for s in segments)
        item = TranscriptItem(
            video_id=video_id,
            title=title,
            transcript=full_text,
            segments=segments,
            language=output_language,
            is_generated=is_generated,
        )
        return FetchResult(
            item=item,
            original_language=original_language,
            output_language=output_language,
            is_generated=is_generated,
            is_translated=is_translated,
            selection_source=selection_source,
        )
    except Exception as exc:
        failure = FetchFailure(
            video_id=video_id,
            title=title,
            exception_type=type(exc).__name__,
            error_message=str(exc),
            category=classify_error(exc),
        )
        item = TranscriptItem(
            video_id=video_id,
            title=title,
            error=str(exc),
        )
        return FetchResult(item=item, failure=failure)


def extract_transcripts_concurrently(
    videos: list[dict[str, Optional[str]]],
    workers: int = 4,
    languages: Optional[list[str]] = None,
    allow_translation: bool = True,
) -> tuple[list[FetchResult], float, int, int]:
    """Fetch multiple transcripts concurrently and return results + metrics."""
    if not videos:
        return [], 0.0, 0, 0

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(
            executor.map(
                lambda v: fetch_transcript(
                    v,
                    languages=languages,
                    allow_translation=allow_translation,
                ),
                videos,
            )
        )
    elapsed = time.perf_counter() - start

    succeeded = sum(1 for r in results if r.failure is None)
    failed = len(results) - succeeded
    return results, elapsed, succeeded, failed


def print_failure_details(batch_size: int, workers: int, failures: list[FetchFailure]) -> None:
    if not failures:
        return
    print(f"\n  Failures for {batch_size} videos, {workers} workers ({len(failures)} failed):")
    for idx, fail in enumerate(failures, start=1):
        clean_msg = " ".join(fail.error_message.split())
        print(f"    [{idx}] video_id={fail.video_id} | title={fail.title!r}")
        print(f"        category={fail.category}")
        print(f"        exception={fail.exception_type}")
        print(f"        message={clean_msg}")


def print_language_summary(
    language_counts: Counter[str],
    source_counts: Counter[str],
    total_succeeded: int,
    total_requests: int,
) -> None:
    print("\n=== Success Rates by Language (original language) ===")
    if total_succeeded == 0:
        print("  No successful transcripts.")
        return

    for lang, count in language_counts.most_common():
        pct_of_succeeded = (count / total_succeeded) * 100
        pct_of_total = (count / total_requests) * 100 if total_requests else 0.0
        print(
            f"  {lang:<10} : {count:>4} "
            f"({pct_of_succeeded:5.1f}% of succeeded, {pct_of_total:5.1f}% of all requests)"
        )

    print("\n=== Selection Source Breakdown ===")
    for source in ("preferred", "translated", "fallback"):
        print(f"  {source:<12} : {source_counts.get(source, 0)}")


def run_benchmark(
    videos: list[dict[str, Optional[str]]],
    batch_sizes: list[int],
    worker_counts: list[int],
    languages: Optional[list[str]] = None,
    allow_translation: bool = True,
) -> None:
    """Run concurrency benchmark across batch sizes and worker counts."""
    header = (
        f"{'Videos':>6} | {'Workers':>7} | {'Time (ms)':>10} | "
        f"{'OK':>4} | {'Fail':>4} | {'Success %':>9} | {'Avg ms/OK':>9}"
    )
    print(header)
    print("-" * len(header))

    category_totals: Counter[str] = Counter()
    language_totals: Counter[str] = Counter()
    source_totals: Counter[str] = Counter()
    all_failures_by_run: list[tuple[int, int, list[FetchFailure]]] = []
    total_requests = 0
    total_succeeded = 0

    for size in batch_sizes:
        if len(videos) < size:
            print(f"{size:>6} | skipped (only {len(videos)} videos available)")
            continue
        subset = videos[:size]
        for workers in worker_counts:
            results, elapsed, succeeded, failed = extract_transcripts_concurrently(
                subset,
                workers=workers,
                languages=languages,
                allow_translation=allow_translation,
            )
            elapsed_ms = elapsed * 1000.0
            success_pct = (succeeded / len(results) * 100.0) if results else 0.0
            avg_ms_ok = f"{elapsed_ms / succeeded:.1f}" if succeeded > 0 else "N/A"
            print(
                f"{size:>6} | {workers:>7} | {elapsed_ms:>10.1f} | "
                f"{succeeded:>4} | {failed:>4} | {success_pct:>8.1f}% | {avg_ms_ok:>9}"
            )
            total_requests += len(results)
            total_succeeded += succeeded

            failures = []
            for r in results:
                if r.failure is not None:
                    failures.append(r.failure)
                    category_totals[r.failure.category] += 1
                else:
                    lang_label = r.original_language or "unknown"
                    language_totals[lang_label] += 1
                    if r.selection_source:
                        source_totals[r.selection_source] += 1

            if failures:
                all_failures_by_run.append((size, workers, failures))

    print_language_summary(language_totals, source_totals, total_succeeded, total_requests)

    if all_failures_by_run:
        print("\n=== Detailed Failures ===")
        for size, workers, failures in all_failures_by_run:
            print_failure_details(size, workers, failures)

    print("\n=== Failure Category Summary ===")
    total_failures = sum(category_totals.values())
    for category in ALL_CATEGORIES:
        count = category_totals.get(category, 0)
        print(f"  {category:<32} : {count}")
    print(f"  {'Total failed requests':<32} : {total_failures}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark YouTube transcript extraction across batch sizes and worker counts."
    )
    parser.add_argument(
        "--url",
        required=True,
        help="YouTube playlist URL (ideally 100+ videos to cover all batch sizes)",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[5, 50, 100],
        help="Video batch sizes to benchmark (default: 5 50 100)",
    )
    parser.add_argument(
        "--workers",
        nargs="+",
        type=int,
        default=[4, 8, 12],
        help="Worker counts to compare (default: 4 8 12)",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=None,
        help=f"Preferred transcript language codes (default: {' '.join(DEFAULT_PREFERRED_LANGUAGES)})",
    )
    parser.add_argument(
        "--no-translate",
        action="store_true",
        help="Disable YouTube transcript translation fallback",
    )
    args = parser.parse_args()

    print(f"Fetching video metadata from: {args.url}")
    t0 = time.perf_counter()
    videos = get_video_metadata(args.url)
    print(f"Found {len(videos)} videos in {time.perf_counter() - t0:.2f}s\n")

    run_benchmark(
        videos=videos,
        batch_sizes=args.sizes,
        worker_counts=args.workers,
        languages=args.languages,
        allow_translation=not args.no_translate,
    )


if __name__ == "__main__":
    main()
