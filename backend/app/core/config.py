import os
from dataclasses import dataclass
from pathlib import Path

_DATA_DIR = (
    Path("/tmp/youtube-study-helper-data")
    if os.getenv("VERCEL")
    else Path(__file__).resolve().parents[2] / "data"
)
_DEFAULT_CACHE_DB = str(_DATA_DIR / "transcript_cache.db")
_DEFAULT_SUMMARY_CACHE_DB = str(_DATA_DIR / "summary_cache.db")


@dataclass(frozen=True)
class Settings:
    default_transcript_workers: int = 4
    max_transcript_workers: int = 16
    default_languages: tuple[str, ...] = ("en",)
    transcript_cache_db_path: str = os.getenv("TRANSCRIPT_CACHE_DB_PATH", _DEFAULT_CACHE_DB)
    transcript_min_request_interval: float = float(os.getenv("TRANSCRIPT_MIN_REQUEST_INTERVAL", "0.0"))
    transcript_max_retries: int = int(os.getenv("TRANSCRIPT_MAX_RETRIES", "2"))
    transcript_backoff_base_seconds: float = float(os.getenv("TRANSCRIPT_BACKOFF_BASE_SECONDS", "1.0"))
    transcript_backoff_max_seconds: float = float(os.getenv("TRANSCRIPT_BACKOFF_MAX_SECONDS", "30.0"))
    transcript_circuit_failure_threshold: int = int(os.getenv("TRANSCRIPT_CIRCUIT_FAILURE_THRESHOLD", "3"))
    transcript_circuit_cooldown_seconds: float = float(os.getenv("TRANSCRIPT_CIRCUIT_COOLDOWN_SECONDS", "60.0"))
    default_chunk_max_tokens: int = int(os.getenv("CHUNK_MAX_TOKENS", "3000"))
    default_chunk_overlap_tokens: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "200"))
    summary_cache_db_path: str = os.getenv("SUMMARY_CACHE_DB_PATH", _DEFAULT_SUMMARY_CACHE_DB)
    summary_prompt_version: str = os.getenv("SUMMARY_PROMPT_VERSION", "v4-hinglish-roman-teacher")


settings = Settings()
