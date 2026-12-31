from typing import Optional

from pydantic import BaseModel, Field


class TranscriptChunk(BaseModel):
    index: int
    text: str
    token_count: int
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    segment_count: int = 0


class ChunkedTranscript(BaseModel):
    video_id: str
    title: Optional[str] = None
    language: Optional[str] = None
    cleaned_text: str
    total_tokens: int
    total_chunks: int
    chunks: list[TranscriptChunk] = Field(default_factory=list)
