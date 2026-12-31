import json
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.schemas.playlist_summary import (
    PlaylistSummarizeRequest,
    PlaylistVideoSummary,
)
from app.schemas.transcript import TranscriptVideoInput
from app.services.lecture_summary import (
    EmptyModelResponseError,
    GeminiAPIError,
    GeminiConfigurationError,
    GeminiQuotaExhaustedError,
    summarize_lecture_stream,
)
from app.services.summarization import chunk_transcript
from app.services.transcript import fetch_transcript
from app.services.youtube import classify_youtube_url, extract_video_links

router = APIRouter(prefix="/api/playlist", tags=["playlist"])


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/summarize")
def summarize_playlist(payload: PlaylistSummarizeRequest) -> StreamingResponse:
    url = payload.url.strip()
    source_type = classify_youtube_url(url)
    if source_type == "invalid":
        raise HTTPException(status_code=400, detail="Invalid YouTube playlist URL.")
    if source_type != "playlist":
        raise HTTPException(
            status_code=400,
            detail="Only YouTube playlist URLs are supported on this endpoint.",
        )

    try:
        video_list = extract_video_links(url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    def _event_stream() -> Iterator[str]:
        transcripts_succeeded = 0
        transcripts_failed = 0
        summaries_succeeded = 0
        summaries_failed = 0

        yield _format_sse(
            "playlist_started",
            {
                "input_url": video_list.input_url,
                "title": video_list.title,
                "total_videos": len(video_list.videos),
            },
        )

        for video in video_list.videos:
            yield _format_sse(
                "video_started",
                {"video": video.model_dump()},
            )

            transcript_item = fetch_transcript(
                TranscriptVideoInput(video_id=video.video_id, title=video.title),
                languages=payload.languages,
            )
            if transcript_item.error:
                transcripts_failed += 1
                result = PlaylistVideoSummary(
                    video=video,
                    transcript_status="failed",
                    transcript_error=transcript_item.error,
                    summary_status="skipped",
                )
                yield _format_sse("video_failed", result.model_dump())
                continue

            transcripts_succeeded += 1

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

                summaries_succeeded += 1
                result = PlaylistVideoSummary(
                    video=video,
                    transcript_status="success",
                    summary_status="success",
                    summary=summary,
                )
                yield _format_sse("video_completed", result.model_dump())
            except (GeminiConfigurationError, GeminiQuotaExhaustedError) as exc:
                summaries_failed += 1
                result = PlaylistVideoSummary(
                    video=video,
                    transcript_status="success",
                    summary_status="failed",
                    summary_error=str(exc),
                )
                yield _format_sse("video_failed", result.model_dump())
                break
            except (ValueError, GeminiAPIError, EmptyModelResponseError) as exc:
                summaries_failed += 1
                result = PlaylistVideoSummary(
                    video=video,
                    transcript_status="success",
                    summary_status="failed",
                    summary_error=str(exc),
                )
                yield _format_sse("video_failed", result.model_dump())

        yield _format_sse(
            "playlist_completed",
            {
                "input_url": video_list.input_url,
                "title": video_list.title,
                "total_videos": len(video_list.videos),
                "transcripts_succeeded": transcripts_succeeded,
                "transcripts_failed": transcripts_failed,
                "summaries_succeeded": summaries_succeeded,
                "summaries_failed": summaries_failed,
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
