from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.core.config import settings


class TranscriptSegment(BaseModel):
    text: str
    start: float
    duration: float


class TranscriptVideoInput(BaseModel):
    video_id: str
    title: Optional[str] = None


class TranscriptExtractRequest(BaseModel):
    videos: list[TranscriptVideoInput]
    languages: Optional[list[str]] = Field(
        default=None,
        description="Preferred transcript language codes in priority order (defaults to ['en'])",
    )
    workers: Optional[int] = Field(
        default=None,
        ge=1,
        le=settings.max_transcript_workers,
        description=f"Number of parallel worker threads (defaults to {settings.default_transcript_workers})",
    )


class TranscriptFromUrlRequest(BaseModel):
    url: str = Field(..., description="A YouTube video or playlist URL")
    languages: Optional[list[str]] = Field(
        default=None,
        description="Preferred transcript language codes in priority order (defaults to ['en'])",
    )
    workers: Optional[int] = Field(
        default=None,
        ge=1,
        le=settings.max_transcript_workers,
        description=f"Number of parallel worker threads (defaults to {settings.default_transcript_workers})",
    )


class TranscriptItem(BaseModel):
    video_id: str
    title: Optional[str] = None
    transcript: Optional[str] = None
    segments: list[TranscriptSegment] = Field(default_factory=list)
    language: Optional[str] = None
    is_generated: Optional[bool] = None
    error: Optional[str] = None


class TranscriptExtractResponse(BaseModel):
    total_videos: int
    succeeded: int
    failed: int
    workers_used: int
    languages_requested: list[str]
    results: list[TranscriptItem]


class TranscriptFromUrlResponse(BaseModel):
    input_url: str
    source_type: Literal["playlist", "video"]
    title: Optional[str] = None
    total_videos: int
    succeeded: int
    failed: int
    workers_used: int
    languages_requested: list[str]
    results: list[TranscriptItem]


class TranscriptCacheUploadRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    title: Optional[str] = None
    transcript: str = Field(..., min_length=1)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    language: Optional[str] = None
    is_generated: Optional[bool] = None


class TranscriptCacheUploadResponse(BaseModel):
    video_id: str
    status: Literal["cached"]
    language: Optional[str] = None
    segment_count: int
