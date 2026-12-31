import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Literal, Optional
from urllib.parse import parse_qs, urlparse

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from app.schemas.video import ExtractResponse, VideoItem

UrlType = Literal["playlist", "video", "invalid"]

_YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
_ISO_DURATION_RE = re.compile(
    r"^PT(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?$"
)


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


def _extract_video_id(url: str) -> Optional[str]:
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    if "v" in params and params["v"]:
        return params["v"][0]
    if "youtu.be" in parsed.netloc:
        vid = parsed.path.strip("/").split("/")[0]
        return vid or None
    if parsed.path.startswith("/shorts/"):
        parts = parsed.path.strip("/").split("/")
        return parts[1] if len(parts) > 1 else None
    return None


def _extract_playlist_id(url: str) -> Optional[str]:
    params = parse_qs(urlparse(url).query)
    return params["list"][0] if params.get("list") else None


def _parse_iso_duration(duration: Optional[str]) -> Optional[float]:
    if not duration:
        return None
    match = _ISO_DURATION_RE.match(duration)
    if not match:
        return None
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    return float(hours * 3600 + minutes * 60 + seconds)


def _youtube_api_get(endpoint: str, params: dict[str, str]) -> dict:
    query = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{_YOUTUBE_API_BASE}/{endpoint}?{query}")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"YouTube Data API error ({exc.code}): {body[:300]}") from exc
    except Exception as exc:
        raise RuntimeError(f"YouTube Data API request failed: {exc}") from exc


def _extract_with_youtube_api(url: str, source_type: UrlType, api_key: str) -> ExtractResponse:
    if source_type == "video":
        video_id = _extract_video_id(url)
        if not video_id:
            raise ValueError("Could not extract video ID from URL.")
        data = _youtube_api_get(
            "videos",
            {"part": "snippet,contentDetails", "id": video_id, "key": api_key},
        )
        items = data.get("items") or []
        if not items:
            raise RuntimeError(f"Video '{video_id}' not found via YouTube Data API.")
        snippet = items[0].get("snippet") or {}
        content_details = items[0].get("contentDetails") or {}
        video = VideoItem(
            video_id=video_id,
            url=_build_video_url(video_id),
            title=snippet.get("title"),
            duration=_parse_iso_duration(content_details.get("duration")),
            position=1,
        )
        return ExtractResponse(
            input_url=url,
            source_type="video",
            title=video.title,
            total_videos=1,
            videos=[video],
        )

    playlist_id = _extract_playlist_id(url)
    if not playlist_id:
        raise ValueError("Could not extract playlist ID from URL.")

    pl_meta = _youtube_api_get(
        "playlists",
        {"part": "snippet", "id": playlist_id, "key": api_key},
    )
    pl_items_meta = pl_meta.get("items") or []
    playlist_title = (
        (pl_items_meta[0].get("snippet") or {}).get("title") if pl_items_meta else None
    )

    videos: list[VideoItem] = []
    page_token: Optional[str] = None
    position = 1

    while True:
        params = {
            "part": "snippet",
            "playlistId": playlist_id,
            "maxResults": "50",
            "key": api_key,
        }
        if page_token:
            params["pageToken"] = page_token
        page = _youtube_api_get("playlistItems", params)

        for entry in page.get("items") or []:
            snippet = entry.get("snippet") or {}
            resource = snippet.get("resourceId") or {}
            video_id = resource.get("videoId")
            if not video_id:
                continue
            videos.append(
                VideoItem(
                    video_id=video_id,
                    url=_build_video_url(video_id),
                    title=snippet.get("title"),
                    duration=None,
                    position=position,
                )
            )
            position += 1

        page_token = page.get("nextPageToken")
        if not page_token:
            break

    return ExtractResponse(
        input_url=url,
        source_type="playlist",
        title=playlist_title,
        total_videos=len(videos),
        videos=videos,
    )


def extract_video_links(url: str) -> ExtractResponse:
    source_type = classify_youtube_url(url)
    if source_type == "invalid":
        raise ValueError("Invalid YouTube video or playlist URL.")

    api_key = os.getenv("YOUTUBE_API_KEY", "").strip()
    if api_key:
        return _extract_with_youtube_api(url, source_type, api_key)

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
