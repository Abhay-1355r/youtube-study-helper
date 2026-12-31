from typing import Literal, Optional

from pydantic import BaseModel, Field


class ExtractRequest(BaseModel):
    url: str = Field(..., description="A YouTube video or playlist URL")


class VideoItem(BaseModel):
    video_id: str
    url: str
    title: Optional[str] = None
    duration: Optional[float] = None
    position: int


class ExtractResponse(BaseModel):
    input_url: str
    source_type: Literal["playlist", "video"]
    title: Optional[str] = None
    total_videos: int
    videos: list[VideoItem]
