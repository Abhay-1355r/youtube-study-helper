import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api import _errors as ytt_errors
from youtube_transcript_api.proxies import GenericProxyConfig, ProxyConfig, WebshareProxyConfig

from app.core.config import settings
from app.schemas.transcript import (
    TranscriptItem,
    TranscriptSegment,
    TranscriptVideoInput,
)
from app.services.transcript_cache import TranscriptCache, get_default_cache

_PERMANENT_ERRORS = (
    ytt_errors.TranscriptsDisabled,
    ytt_errors.NoTranscriptFound,
    ytt_errors.TranslationLanguageNotAvailable,
    ytt_errors.VideoUnavailable,
    ytt_errors.VideoUnplayable,
    ytt_errors.AgeRestricted,
    ytt_errors.InvalidVideoId,
)
_RATE_LIMIT_ERRORS = (
    ytt_errors.IpBlocked,
    ytt_errors.RequestBlocked,
)


def is_ip_blocked_error(exc: Exception) -> bool:
    """Return True if YouTube explicitly blocked the IP/request (should not retry)."""
    return isinstance(exc, _RATE_LIMIT_ERRORS)


def is_rate_limit_error(exc: Exception) -> bool:
    """Return True if an exception represents YouTube HTTP 429 or IP/request blocking."""
    if isinstance(exc, _RATE_LIMIT_ERRORS):
        return True
    message_lower = str(exc).lower()
    return "429" in message_lower or "too many requests" in message_lower


def is_permanent_transcript_error(exc: Exception) -> bool:
    """Return True for permanent failures that should never be retried."""
    return isinstance(exc, _PERMANENT_ERRORS)


class TranscriptRateLimiter:
    """Thread-safe request pacing and exponential backoff configuration."""

    def __init__(
        self,
        min_interval_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
        backoff_base_seconds: Optional[float] = None,
        backoff_max_seconds: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval_seconds = max(
            0.0,
            settings.transcript_min_request_interval
            if min_interval_seconds is None
            else min_interval_seconds,
        )
        self.max_retries = max(
            0,
            settings.transcript_max_retries if max_retries is None else max_retries,
        )
        self.backoff_base_seconds = max(
            0.0,
            settings.transcript_backoff_base_seconds
            if backoff_base_seconds is None
            else backoff_base_seconds,
        )
        self.backoff_max_seconds = max(
            self.backoff_base_seconds,
            settings.transcript_backoff_max_seconds
            if backoff_max_seconds is None
            else backoff_max_seconds,
        )
        self._clock = clock
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._next_allowed_time = 0.0

    def wait_turn(self) -> None:
        """Space out outbound requests across threads when min_interval_seconds > 0."""
        if self.min_interval_seconds <= 0:
            return

        with self._lock:
            now = self._clock()
            wait_seconds = self._next_allowed_time - now
            if wait_seconds > 0:
                self._next_allowed_time += self.min_interval_seconds
            else:
                wait_seconds = 0.0
                self._next_allowed_time = now + self.min_interval_seconds

        if wait_seconds > 0:
            self._sleep(wait_seconds)

    def backoff_delay(self, attempt: int) -> float:
        """Compute exponential backoff delay for retry attempt (0-indexed)."""
        return min(self.backoff_max_seconds, self.backoff_base_seconds * (2**attempt))


class TranscriptCircuitBreaker:
    """Thread-safe circuit breaker that pauses outbound requests after repeated rate limits."""

    def __init__(
        self,
        failure_threshold: Optional[int] = None,
        cooldown_seconds: Optional[float] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = max(
            1,
            settings.transcript_circuit_failure_threshold
            if failure_threshold is None
            else failure_threshold,
        )
        self.cooldown_seconds = max(
            0.0,
            settings.transcript_circuit_cooldown_seconds
            if cooldown_seconds is None
            else cooldown_seconds,
        )
        self._clock = clock
        self._lock = threading.Lock()
        self._consecutive_rate_limits = 0
        self._opened_until = 0.0

    def allow_request(self) -> bool:
        """Return False while the circuit is open and cooldown has not expired."""
        with self._lock:
            if self._opened_until == 0.0:
                return True
            if self._clock() >= self._opened_until:
                # Cooldown expired: allow a probe request and reset open marker.
                self._opened_until = 0.0
                return True
            return False

    def is_open(self) -> bool:
        with self._lock:
            return self._opened_until > 0.0 and self._clock() < self._opened_until

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_rate_limits = 0
            self._opened_until = 0.0

    def record_rate_limit(self) -> bool:
        """Record a rate-limit failure; return True if this tripped the circuit open."""
        with self._lock:
            self._consecutive_rate_limits += 1
            if self._consecutive_rate_limits >= self.failure_threshold:
                self._opened_until = self._clock() + self.cooldown_seconds
                return True
            return False


_default_rate_limiter: Optional[TranscriptRateLimiter] = None
_default_circuit_breaker: Optional[TranscriptCircuitBreaker] = None
_state_lock = threading.Lock()


def get_default_rate_limiter() -> TranscriptRateLimiter:
    global _default_rate_limiter
    if _default_rate_limiter is None:
        with _state_lock:
            if _default_rate_limiter is None:
                _default_rate_limiter = TranscriptRateLimiter()
    return _default_rate_limiter


def get_default_circuit_breaker() -> TranscriptCircuitBreaker:
    global _default_circuit_breaker
    if _default_circuit_breaker is None:
        with _state_lock:
            if _default_circuit_breaker is None:
                _default_circuit_breaker = TranscriptCircuitBreaker()
    return _default_circuit_breaker


_SUPADATA_TRANSCRIPT_URL = "https://api.supadata.ai/v1/transcript"


def _fetch_with_supadata(
    video: TranscriptVideoInput,
    languages: list[str],
    api_key: str,
) -> Optional[TranscriptItem]:
    """Fallback transcript fetch via Supadata REST API when direct YouTube access is blocked."""
    video_url = f"https://www.youtube.com/watch?v={video.video_id}"
    attempts: list[Optional[str]] = []
    for lang in languages:
        if lang and lang not in attempts:
            attempts.append(lang)
    attempts.append(None)  # Final auto-detect attempt if preferred language is absent

    last_exc: Optional[Exception] = None
    data: Optional[dict] = None
    for lang in attempts:
        params = {"url": video_url, "mode": "auto"}
        if lang:
            params["lang"] = lang
        query = urllib.parse.urlencode(params)
        req = urllib.request.Request(
            f"{_SUPADATA_TRANSCRIPT_URL}?{query}",
            headers={
                "x-api-key": api_key,
                "Accept": "application/json",
                "User-Agent": "youtube-study-helper/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                candidate = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            last_exc = RuntimeError(f"Supadata API error ({exc.code}): {body[:200]}")
            if exc.code in (401, 403, 429):
                raise last_exc from exc
            continue
        if candidate.get("content"):
            data = candidate
            break
        if candidate.get("error") == "transcript-unavailable":
            detail = candidate.get("details") or candidate.get("message") or "No transcript available for this video."
            last_exc = RuntimeError(str(detail))

    if data is None:
        if last_exc is not None:
            raise last_exc
        return None

    raw_content = data.get("content")
    segments: list[TranscriptSegment] = []
    if isinstance(raw_content, list):
        for entry in raw_content:
            text = str(entry.get("text", "")).strip()
            if not text:
                continue
            start_ms = float(entry.get("offset", 0) or 0)
            dur_ms = float(entry.get("duration", 0) or 0)
            segments.append(
                TranscriptSegment(
                    text=text,
                    start=start_ms / 1000.0,
                    duration=dur_ms / 1000.0,
                )
            )
        full_text = " ".join(s.text for s in segments).strip()
    elif isinstance(raw_content, str):
        full_text = raw_content.strip()
    else:
        return None

    if not full_text:
        return None

    return TranscriptItem(
        video_id=video.video_id,
        title=video.title,
        transcript=full_text,
        segments=segments,
        language=data.get("lang") or (languages[0] if languages else None),
        is_generated=None,
    )


def _try_supadata_fallback(
    video: TranscriptVideoInput,
    languages: list[str],
    cache: TranscriptCache,
    breaker: TranscriptCircuitBreaker,
) -> Optional[TranscriptItem]:
    api_key = os.getenv("SUPADATA_API_KEY", "").strip()
    if not api_key:
        return None
    item = _fetch_with_supadata(video, languages=languages, api_key=api_key)
    if item is not None:
        breaker.record_success()
        cache.set(item)
        return item
    return None


def _build_proxy_config() -> Optional[ProxyConfig]:
    """Build an optional youtube-transcript-api ProxyConfig from environment variables."""
    ws_user = os.getenv("WEBSHARE_PROXY_USERNAME", "").strip()
    ws_pass = os.getenv("WEBSHARE_PROXY_PASSWORD", "").strip()
    if ws_user and ws_pass:
        return WebshareProxyConfig(proxy_username=ws_user, proxy_password=ws_pass)

    generic_url = os.getenv("TRANSCRIPT_PROXY_URL", "").strip()
    if generic_url:
        return GenericProxyConfig(http_url=generic_url, https_url=generic_url)

    return None


def _resolve_languages(languages: Optional[list[str]]) -> list[str]:
    if languages:
        cleaned = [lang.strip() for lang in languages if lang and lang.strip()]
        if cleaned:
            return cleaned
    return list(settings.default_languages)


def _resolve_workers(workers: Optional[int]) -> int:
    if workers is None:
        return settings.default_transcript_workers
    return max(1, min(workers, settings.max_transcript_workers))


def fetch_transcript(
    video: TranscriptVideoInput,
    languages: Optional[list[str]] = None,
    cache: Optional[TranscriptCache] = None,
    rate_limiter: Optional[TranscriptRateLimiter] = None,
    circuit_breaker: Optional[TranscriptCircuitBreaker] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> TranscriptItem:
    selected_languages = _resolve_languages(languages)
    active_cache = cache if cache is not None else get_default_cache()

    cached = active_cache.get(
        video.video_id,
        title=video.title,
        languages=selected_languages,
    )
    if cached is not None:
        return cached

    active_limiter = rate_limiter if rate_limiter is not None else get_default_rate_limiter()
    active_breaker = (
        circuit_breaker if circuit_breaker is not None else get_default_circuit_breaker()
    )

    last_error = ""
    for attempt in range(active_limiter.max_retries + 1):
        if not active_breaker.allow_request():
            try:
                fallback = _try_supadata_fallback(
                    video, selected_languages, active_cache, active_breaker
                )
                if fallback is not None:
                    return fallback
            except Exception as sup_exc:
                last_error = str(sup_exc)
                break
            return TranscriptItem(
                video_id=video.video_id,
                title=video.title,
                error=(
                    "YouTube transcript requests temporarily paused due to repeated "
                    "rate limiting (circuit breaker open)."
                ),
            )

        active_limiter.wait_turn()

        try:
            proxy_config = _build_proxy_config()
            ytt_api = (
                YouTubeTranscriptApi(proxy_config=proxy_config)
                if proxy_config is not None
                else YouTubeTranscriptApi()
            )
            fetched = ytt_api.fetch(
                video.video_id,
                languages=selected_languages,
            )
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
                video_id=video.video_id,
                title=video.title,
                transcript=full_text,
                segments=segments,
                language=getattr(fetched, "language_code", None),
                is_generated=getattr(fetched, "is_generated", None),
            )
            active_breaker.record_success()
            active_cache.set(item)
            return item
        except Exception as exc:
            last_error = str(exc)
            if is_permanent_transcript_error(exc):
                break
            if is_ip_blocked_error(exc):
                active_breaker.record_rate_limit()
                try:
                    fallback = _try_supadata_fallback(
                        video, selected_languages, active_cache, active_breaker
                    )
                    if fallback is not None:
                        return fallback
                except Exception as sup_exc:
                    last_error = str(sup_exc)
                break
            if is_rate_limit_error(exc):
                tripped = active_breaker.record_rate_limit()
                if tripped or attempt >= active_limiter.max_retries:
                    try:
                        fallback = _try_supadata_fallback(
                            video, selected_languages, active_cache, active_breaker
                        )
                        if fallback is not None:
                            return fallback
                    except Exception as sup_exc:
                        last_error = str(sup_exc)
                    break
                sleep_fn(active_limiter.backoff_delay(attempt))
                continue
            # Other transient/block errors (e.g., HTTP 403 Forbidden from YouTube player API)
            try:
                fallback = _try_supadata_fallback(
                    video, selected_languages, active_cache, active_breaker
                )
                if fallback is not None:
                    return fallback
            except Exception as sup_exc:
                last_error = str(sup_exc)
            break

    return TranscriptItem(
        video_id=video.video_id,
        title=video.title,
        error=last_error,
    )


def extract_all(
    videos: list[TranscriptVideoInput],
    workers: Optional[int] = None,
    languages: Optional[list[str]] = None,
    cache: Optional[TranscriptCache] = None,
    rate_limiter: Optional[TranscriptRateLimiter] = None,
    circuit_breaker: Optional[TranscriptCircuitBreaker] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[TranscriptItem], int, list[str]]:
    resolved_workers = _resolve_workers(workers)
    resolved_languages = _resolve_languages(languages)
    active_cache = cache if cache is not None else get_default_cache()
    active_limiter = rate_limiter if rate_limiter is not None else get_default_rate_limiter()
    active_breaker = (
        circuit_breaker if circuit_breaker is not None else get_default_circuit_breaker()
    )

    if not videos:
        return [], resolved_workers, resolved_languages

    effective_workers = min(resolved_workers, len(videos))

    def _task(video: TranscriptVideoInput) -> TranscriptItem:
        return fetch_transcript(
            video,
            languages=resolved_languages,
            cache=active_cache,
            rate_limiter=active_limiter,
            circuit_breaker=active_breaker,
            sleep_fn=sleep_fn,
        )

    with ThreadPoolExecutor(max_workers=effective_workers) as executor:
        results = list(executor.map(_task, videos))

    return results, resolved_workers, resolved_languages
