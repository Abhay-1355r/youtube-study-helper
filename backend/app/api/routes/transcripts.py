from fastapi import APIRouter, HTTPException

from app.schemas.transcript import (
    TranscriptExtractRequest,
    TranscriptExtractResponse,
    TranscriptFromUrlRequest,
    TranscriptFromUrlResponse,
    TranscriptVideoInput,
)
from app.services.transcript import extract_all
from app.services.youtube import extract_video_links

router = APIRouter(prefix="/api/transcripts", tags=["transcripts"])


@router.post("/extract", response_model=TranscriptExtractResponse)
def extract_transcripts(payload: TranscriptExtractRequest) -> TranscriptExtractResponse:
    results, workers_used, languages_requested = extract_all(
        videos=payload.videos,
        workers=payload.workers,
        languages=payload.languages,
    )
    succeeded = sum(1 for item in results if item.error is None)
    failed = len(results) - succeeded

    return TranscriptExtractResponse(
        total_videos=len(results),
        succeeded=succeeded,
        failed=failed,
        workers_used=workers_used,
        languages_requested=languages_requested,
        results=results,
    )


@router.post("/from-url", response_model=TranscriptFromUrlResponse)
def extract_transcripts_from_url(
    payload: TranscriptFromUrlRequest,
) -> TranscriptFromUrlResponse:
    try:
        video_list = extract_video_links(payload.url.strip())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    inputs = [
        TranscriptVideoInput(video_id=video.video_id, title=video.title)
        for video in video_list.videos
    ]
    results, workers_used, languages_requested = extract_all(
        videos=inputs,
        workers=payload.workers,
        languages=payload.languages,
    )
    succeeded = sum(1 for item in results if item.error is None)
    failed = len(results) - succeeded

    return TranscriptFromUrlResponse(
        input_url=video_list.input_url,
        source_type=video_list.source_type,
        title=video_list.title,
        total_videos=len(results),
        succeeded=succeeded,
        failed=failed,
        workers_used=workers_used,
        languages_requested=languages_requested,
        results=results,
    )
