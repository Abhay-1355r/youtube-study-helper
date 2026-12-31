from fastapi import APIRouter, HTTPException

from app.schemas.video import ExtractRequest, ExtractResponse
from app.services.youtube import extract_video_links

router = APIRouter(prefix="/api/videos", tags=["videos"])


@router.post("/extract", response_model=ExtractResponse)
def extract_videos(payload: ExtractRequest) -> ExtractResponse:
    try:
        return extract_video_links(payload.url.strip())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
