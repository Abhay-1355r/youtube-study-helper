from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.core.config import settings
from app.schemas.lecture_summary import LectureSummary
from app.schemas.video import VideoItem


class PlaylistSummarizeRequest(BaseModel):
    url: str = Field(..., description="A YouTube playlist URL")
    languages: Optional[list[str]] = Field(
        default=None,
        description="Preferred transcript language codes in priority order (defaults to ['en'])",
    )
    workers: Optional[int] = Field(
        default=None,
        ge=1,
        le=settings.max_transcript_workers,
        description=f"Number of parallel transcript worker threads (defaults to {settings.default_transcript_workers})",
    )
    max_tokens: int = Field(
        default=settings.default_chunk_max_tokens,
        gt=0,
        description="Maximum estimated tokens per chunk",
    )
    overlap_tokens: int = Field(
        default=settings.default_chunk_overlap_tokens,
        ge=0,
        description="Overlap tokens between adjacent chunks",
    )
    model: Optional[str] = Field(default=None, description="Optional Gemini model override")


class PlaylistVideoSummary(BaseModel):
    video: VideoItem
    transcript_status: Literal["success", "failed"]
    transcript_error: Optional[str] = None
    summary_status: Literal["success", "failed", "skipped"]
    summary_error: Optional[str] = None
    summary: Optional[LectureSummary] = None


class PlaylistSummarizeResponse(BaseModel):
    input_url: str
    title: Optional[str] = None
    total_videos: int
    transcripts_succeeded: int
    transcripts_failed: int
    summaries_succeeded: int
    summaries_failed: int
    results: list[PlaylistVideoSummary] = Field(default_factory=list)
