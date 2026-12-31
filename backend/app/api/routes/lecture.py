import json
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.schemas.lecture_summary import (
    LectureFromUrlRequest,
    LectureFromUrlResponse,
    LectureSummarizeRequest,
    LectureSummary,
)
from app.schemas.transcript import TranscriptItem, TranscriptVideoInput
from app.services.lecture_summary import (
    EmptyModelResponseError,
    GeminiAPIError,
    GeminiConfigurationError,
    GeminiQuotaExhaustedError,
    summarize_lecture,
    summarize_lecture_stream,
)
from app.services.summarization import chunk_transcript
from app.services.transcript import fetch_transcript
from app.services.youtube import classify_youtube_url, extract_video_links

router = APIRouter(prefix="/api/lecture", tags=["lecture"])


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/summarize", response_model=LectureSummary)
def summarize_lecture_endpoint(payload: LectureSummarizeRequest) -> LectureSummary:
    item = TranscriptItem(
        video_id=payload.video_id,
        title=payload.title,
        transcript=payload.transcript,
        segments=payload.segments,
        language=payload.language,
    )

    try:
        chunked = chunk_transcript(
            item,
            max_tokens=payload.max_tokens,
            overlap_tokens=payload.overlap_tokens,
        )
        return summarize_lecture(
            chunked,
            model=payload.model,
            max_tokens=payload.max_tokens,
            overlap_tokens=payload.overlap_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GeminiConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except (GeminiAPIError, EmptyModelResponseError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/from-url", response_model=LectureFromUrlResponse)
def summarize_lecture_from_url(payload: LectureFromUrlRequest) -> LectureFromUrlResponse:
    url = payload.url.strip()
    source_type = classify_youtube_url(url)
    if source_type == "invalid":
        raise HTTPException(status_code=400, detail="Invalid YouTube video URL.")
    if source_type == "playlist":
        raise HTTPException(
            status_code=400,
            detail="Playlist URLs are not supported on this endpoint. Provide a single YouTube video URL.",
        )

    try:
        video_response = extract_video_links(url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    if not video_response.videos:
        raise HTTPException(status_code=502, detail="Could not extract video metadata from URL.")

    video = video_response.videos[0]
    transcript_item = fetch_transcript(
        TranscriptVideoInput(video_id=video.video_id, title=video.title),
        languages=payload.languages,
    )
    if transcript_item.error:
        raise HTTPException(
            status_code=422,
            detail=f"Transcript unavailable for video '{video.video_id}': {transcript_item.error}",
        )

    try:
        chunked = chunk_transcript(
            transcript_item,
            max_tokens=payload.max_tokens,
            overlap_tokens=payload.overlap_tokens,
        )
        summary = summarize_lecture(
            chunked,
            model=payload.model,
            max_tokens=payload.max_tokens,
            overlap_tokens=payload.overlap_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except GeminiConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except (GeminiAPIError, EmptyModelResponseError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return LectureFromUrlResponse(video=video, summary=summary)


@router.post("/from-url/stream")
def summarize_lecture_from_url_stream(payload: LectureFromUrlRequest) -> StreamingResponse:
    url = payload.url.strip()
    source_type = classify_youtube_url(url)
    if source_type == "invalid":
        raise HTTPException(status_code=400, detail="Invalid YouTube video URL.")
    if source_type == "playlist":
        raise HTTPException(
            status_code=400,
            detail="Playlist URLs are not supported on this endpoint. Provide a single YouTube video URL.",
        )

    try:
        video_response = extract_video_links(url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    if not video_response.videos:
        raise HTTPException(status_code=502, detail="Could not extract video metadata from URL.")

    video = video_response.videos[0]

    def _event_stream() -> Iterator[str]:
        yield _format_sse("video_started", {"video": video.model_dump()})

        transcript_item = fetch_transcript(
            TranscriptVideoInput(video_id=video.video_id, title=video.title),
            languages=payload.languages,
        )
        if transcript_item.error:
            yield _format_sse(
                "video_failed",
                {
                    "video": video.model_dump(),
                    "error": f"Transcript unavailable for video '{video.video_id}': {transcript_item.error}",
                },
            )
            return

        try:
            chunked = chunk_transcript(
                transcript_item,
                max_tokens=payload.max_tokens,
                overlap_tokens=payload.overlap_tokens,
            )
            chunk_index = 0
            summary = None
            for event_kind, event_payload in summarize_lecture_stream(
                chunked,
                model=payload.model,
                max_tokens=payload.max_tokens,
                overlap_tokens=payload.overlap_tokens,
            ):
                if event_kind == "chunk":
                    yield _format_sse(
                        "summary_chunk",
                        {
                            "video_id": video.video_id,
                            "chunk_index": chunk_index,
                            "text": event_payload,
                        },
                    )
                    chunk_index += 1
                elif event_kind == "complete":
                    summary = event_payload

            if summary is None:
                raise EmptyModelResponseError("Gemini returned an empty response.")

            yield _format_sse(
                "video_completed",
                {
                    "video": video.model_dump(),
                    "summary": summary.model_dump(),
                },
            )
        except (
            ValueError,
            GeminiConfigurationError,
            GeminiQuotaExhaustedError,
            GeminiAPIError,
            EmptyModelResponseError,
        ) as exc:
            yield _format_sse(
                "video_failed",
                {
                    "video": video.model_dump(),
                    "error": str(exc),
                },
            )

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
