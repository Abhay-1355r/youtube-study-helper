from typing import Optional

from pydantic import BaseModel, Field

from app.core.config import settings
from app.schemas.transcript import TranscriptSegment
from app.schemas.video import VideoItem


class LectureSummarizeRequest(BaseModel):
    video_id: str = Field(default="lecture", description="Optional video identifier")
    title: Optional[str] = None
    transcript: Optional[str] = Field(default=None, description="Plain lecture transcript text")
    segments: list[TranscriptSegment] = Field(
        default_factory=list,
        description="Optional timestamped transcript segments",
    )
    language: Optional[str] = None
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


class LectureFromUrlRequest(BaseModel):
    url: str = Field(..., description="A YouTube video URL")
    languages: Optional[list[str]] = Field(
        default=None,
        description="Preferred transcript language codes in priority order (defaults to ['en'])",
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


class ChunkSummary(BaseModel):
    chunk_index: int
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    summary: str


class LectureSummary(BaseModel):
    video_id: str
    title: Optional[str] = None
    original_language: Optional[str] = None
    output_language: str = "hinglish"
    model: str
    chunk_summaries: list[ChunkSummary] = Field(default_factory=list)
    final_explanation: str


class LectureFromUrlResponse(BaseModel):
    video: VideoItem
    summary: LectureSummary
