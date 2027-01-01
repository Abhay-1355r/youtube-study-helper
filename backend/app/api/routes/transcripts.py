import hmac
import os
from typing import Optional

from fastapi import APIRouter, Header, HTTPException

from app.schemas.transcript import (
    TranscriptCacheUploadRequest,
    TranscriptCacheUploadResponse,
    TranscriptExtractRequest,
    TranscriptExtractResponse,
    TranscriptFromUrlRequest,
    TranscriptFromUrlResponse,
    TranscriptItem,
    TranscriptVideoInput,
)
from app.services.transcript import extract_all
from app.services.transcript_cache import get_default_cache
from app.services.youtube import extract_video_links

router = APIRouter(prefix="/api/transcripts", tags=["transcripts"])


@router.post("/cache", response_model=TranscriptCacheUploadResponse)
def upload_cached_transcript(
    payload: TranscriptCacheUploadRequest,
    x_sync_token: Optional[str] = Header(default=None, alias="X-Sync-Token"),
) -> TranscriptCacheUploadResponse:
    expected_token = os.getenv("TRANSCRIPT_SYNC_TOKEN", "").strip()
    if not expected_token:
        raise HTTPException(
            status_code=503,
            detail="Transcript sync endpoint is disabled (TRANSCRIPT_SYNC_TOKEN not configured).",
        )

    if not x_sync_token or not hmac.compare_digest(x_sync_token, expected_token):
        raise HTTPException(status_code=401, detail="Invalid or missing X-Sync-Token.")

    cleaned_transcript = payload.transcript.strip()
    if not cleaned_transcript:
        raise HTTPException(status_code=400, detail="Transcript text must not be empty.")

    item = TranscriptItem(
        video_id=payload.video_id.strip(),
        title=payload.title,
        transcript=cleaned_transcript,
        segments=payload.segments,
        language=payload.language,
        is_generated=payload.is_generated,
    )
    get_default_cache().set(item)

    return TranscriptCacheUploadResponse(
        video_id=item.video_id,
        status="cached",
        language=item.language,
        segment_count=len(item.segments),
    )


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
