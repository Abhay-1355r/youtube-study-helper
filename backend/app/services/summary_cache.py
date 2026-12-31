import hashlib
import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.schemas.lecture_summary import LectureSummary


def hash_transcript(text: str) -> str:
    """Return a deterministic SHA-256 hex digest for transcript content."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def build_summary_cache_key(
    video_id: str,
    transcript_text: str,
    model: str,
    max_tokens: int,
    overlap_tokens: int,
    prompt_version: str,
) -> tuple[str, str]:
    """Build (cache_key, transcript_hash) from all cache-affecting dimensions."""
    transcript_hash = hash_transcript(transcript_text)
    payload = json.dumps(
        {
            "video_id": video_id,
            "transcript_hash": transcript_hash,
            "model": model,
            "max_tokens": max_tokens,
            "overlap_tokens": overlap_tokens,
            "prompt_version": prompt_version,
        },
        sort_keys=True,
    )
    cache_key = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return cache_key, transcript_hash


class LectureSummaryCache:
    """Thread-safe SQLite cache for completed lecture summaries."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path if db_path is not None else settings.summary_cache_db_path)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS lecture_summary_cache (
                        cache_key TEXT PRIMARY KEY,
                        video_id TEXT NOT NULL,
                        transcript_hash TEXT NOT NULL,
                        model TEXT NOT NULL,
                        max_tokens INTEGER NOT NULL,
                        overlap_tokens INTEGER NOT NULL,
                        prompt_version TEXT NOT NULL,
                        summary_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )

    def get(
        self,
        video_id: str,
        transcript_text: str,
        model: str,
        max_tokens: int,
        overlap_tokens: int,
        prompt_version: str,
    ) -> Optional[LectureSummary]:
        """Return a cached LectureSummary if every key dimension matches, else None."""
        cache_key, _ = build_summary_cache_key(
            video_id=video_id,
            transcript_text=transcript_text,
            model=model,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            prompt_version=prompt_version,
        )
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT summary_json
                FROM lecture_summary_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()

        if row is None:
            return None

        return LectureSummary.model_validate_json(row["summary_json"])

    def set(
        self,
        summary: LectureSummary,
        transcript_text: str,
        max_tokens: int,
        overlap_tokens: int,
        prompt_version: str,
    ) -> None:
        """Persist a completed summary; incomplete summaries are never cached."""
        if not summary.final_explanation or not summary.final_explanation.strip():
            return

        cache_key, transcript_hash = build_summary_cache_key(
            video_id=summary.video_id,
            transcript_text=transcript_text,
            model=summary.model,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
            prompt_version=prompt_version,
        )
        summary_json = summary.model_dump_json()
        created_at = datetime.now(timezone.utc).isoformat()

        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO lecture_summary_cache (
                        cache_key,
                        video_id,
                        transcript_hash,
                        model,
                        max_tokens,
                        overlap_tokens,
                        prompt_version,
                        summary_json,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        summary_json = excluded.summary_json,
                        created_at = excluded.created_at
                    """,
                    (
                        cache_key,
                        summary.video_id,
                        transcript_hash,
                        summary.model,
                        max_tokens,
                        overlap_tokens,
                        prompt_version,
                        summary_json,
                        created_at,
                    ),
                )


_default_summary_cache: Optional[LectureSummaryCache] = None
_default_summary_cache_lock = threading.Lock()


def get_default_summary_cache() -> LectureSummaryCache:
    """Return the process-wide default SQLite lecture summary cache."""
    global _default_summary_cache
    if _default_summary_cache is None:
        with _default_summary_cache_lock:
            if _default_summary_cache is None:
                _default_summary_cache = LectureSummaryCache()
    return _default_summary_cache
