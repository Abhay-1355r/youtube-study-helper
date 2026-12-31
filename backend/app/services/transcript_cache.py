import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.core.config import settings
from app.schemas.transcript import TranscriptItem, TranscriptSegment


class TranscriptCache:
    """Thread-safe SQLite cache for successfully fetched YouTube transcripts."""

    def __init__(self, db_path: Optional[str | Path] = None) -> None:
        self.db_path = Path(db_path if db_path is not None else settings.transcript_cache_db_path)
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
                    CREATE TABLE IF NOT EXISTS transcript_cache (
                        video_id TEXT PRIMARY KEY,
                        title TEXT,
                        transcript TEXT NOT NULL,
                        segments_json TEXT NOT NULL,
                        language TEXT,
                        is_generated INTEGER,
                        fetched_at TEXT NOT NULL
                    )
                    """
                )

    def get(
        self,
        video_id: str,
        title: Optional[str] = None,
        languages: Optional[list[str]] = None,
    ) -> Optional[TranscriptItem]:
        """Return a cached TranscriptItem by video_id if it satisfies languages, else None."""
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT video_id, title, transcript, segments_json, language, is_generated
                FROM transcript_cache
                WHERE video_id = ?
                """,
                (video_id,),
            ).fetchone()

        if row is None:
            return None

        if languages:
            allowed = {lang.strip().lower() for lang in languages if lang and lang.strip()}
            cached_lang = (row["language"] or "").strip().lower()
            if allowed and cached_lang not in allowed:
                return None

        raw_segments = json.loads(row["segments_json"])
        segments = [TranscriptSegment(**seg) for seg in raw_segments]
        is_generated = None if row["is_generated"] is None else bool(row["is_generated"])

        return TranscriptItem(
            video_id=row["video_id"],
            title=title if title is not None else row["title"],
            transcript=row["transcript"],
            segments=segments,
            language=row["language"],
            is_generated=is_generated,
        )

    def set(self, item: TranscriptItem) -> None:
        """Persist a successfully fetched transcript; failed items are never cached."""
        if item.error is not None or item.transcript is None:
            return

        segments_json = json.dumps([seg.model_dump() for seg in item.segments])
        fetched_at = datetime.now(timezone.utc).isoformat()
        is_generated_int = None if item.is_generated is None else int(item.is_generated)

        with self._lock, closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO transcript_cache (
                        video_id, title, transcript, segments_json, language, is_generated, fetched_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(video_id) DO UPDATE SET
                        title = excluded.title,
                        transcript = excluded.transcript,
                        segments_json = excluded.segments_json,
                        language = excluded.language,
                        is_generated = excluded.is_generated,
                        fetched_at = excluded.fetched_at
                    """,
                    (
                        item.video_id,
                        item.title,
                        item.transcript,
                        segments_json,
                        item.language,
                        is_generated_int,
                        fetched_at,
                    ),
                )

    def get_metadata(self, video_id: str) -> Optional[dict[str, Optional[str]]]:
        """Return cache metadata (language, fetched_at) for a cached video_id."""
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT video_id, language, fetched_at
                FROM transcript_cache
                WHERE video_id = ?
                """,
                (video_id,),
            ).fetchone()

        if row is None:
            return None
        return {
            "video_id": row["video_id"],
            "language": row["language"],
            "fetched_at": row["fetched_at"],
        }


_default_cache: Optional[TranscriptCache] = None
_default_cache_lock = threading.Lock()


def get_default_cache() -> TranscriptCache:
    """Return the process-wide default SQLite transcript cache."""
    global _default_cache
    if _default_cache is None:
        with _default_cache_lock:
            if _default_cache is None:
                _default_cache = TranscriptCache()
    return _default_cache
