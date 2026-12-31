from typing import Literal
from urllib.parse import parse_qs, urlparse

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from app.schemas.video import ExtractResponse, VideoItem

UrlType = Literal["playlist", "video", "invalid"]


def classify_youtube_url(url: str) -> UrlType:
    parsed = urlparse(url)
    params = parse_qs(parsed.query)

    if "list" in params:
        return "playlist"

    if "youtu.be" in parsed.netloc:
        return "video"

    if "watch" in parsed.path and "v" in params:
        return "video"

    if parsed.path.startswith("/shorts/"):
        return "video"

    return "invalid"


def _build_video_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def extract_video_links(url: str) -> ExtractResponse:
    source_type = classify_youtube_url(url)
    if source_type == "invalid":
        raise ValueError("Invalid YouTube video or playlist URL.")

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": "in_playlist",
    }

    try:
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except DownloadError as exc:
        raise RuntimeError(f"Failed to fetch YouTube data: {exc}") from exc

    if not info:
        raise RuntimeError("No metadata returned from YouTube.")

    videos: list[VideoItem] = []

    if source_type == "playlist":
        entries = info.get("entries") or []
        for idx, entry in enumerate(entries, start=1):
            if not entry:
                continue
            video_id = entry.get("id")
            if not video_id:
                continue
            videos.append(
                VideoItem(
                    video_id=video_id,
                    url=_build_video_url(video_id),
                    title=entry.get("title"),
                    duration=entry.get("duration"),
                    position=idx,
                )
            )
    else:
        video_id = info.get("id")
        if not video_id:
            raise RuntimeError("Could not extract video ID from URL.")
        videos.append(
            VideoItem(
                video_id=video_id,
                url=_build_video_url(video_id),
                title=info.get("title"),
                duration=info.get("duration"),
                position=1,
            )
        )

    return ExtractResponse(
        input_url=url,
        source_type=source_type,
        title=info.get("title"),
        total_videos=len(videos),
        videos=videos,
    )
