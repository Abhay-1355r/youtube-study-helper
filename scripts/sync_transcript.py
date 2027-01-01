#!/usr/bin/env python3
"""Fetch YouTube transcripts from your local residential IP and sync them to Morphix."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi
from yt_dlp import YoutubeDL

DEFAULT_SERVER = "https://summarizer.morphix.in"
DEFAULT_LANGUAGES = "hi,en"
ENV_FILE = Path(__file__).resolve().parent / ".env.sync"


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def _extract_video_entries(url: str) -> list[tuple[str, Optional[str]]]:
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    is_playlist = "list" in params

    if not is_playlist:
        vid = None
        if "youtu.be" in parsed.netloc:
            vid = parsed.path.strip("/").split("/")[0] or None
        elif "v" in params and params["v"]:
            vid = params["v"][0]
        elif parsed.path.startswith("/shorts/"):
            parts = parsed.path.strip("/").split("/")
            vid = parts[1] if len(parts) > 1 else None
        if vid and len(vid) == 11:
            title = None
            try:
                with YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True}) as ydl:
                    info = ydl.extract_info(url, download=False)
                    title = info.get("title") if info else None
            except Exception:
                pass
            return [(vid, title)]

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": "in_playlist",
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info:
        raise RuntimeError(f"Could not extract video info for: {url}")

    if "entries" in info and info["entries"]:
        entries: list[tuple[str, Optional[str]]] = []
        for entry in info["entries"]:
            if entry and entry.get("id"):
                entries.append((entry["id"], entry.get("title")))
        return entries

    vid = info.get("id")
    if not vid:
        raise RuntimeError(f"Could not determine video ID for: {url}")
    return [(vid, info.get("title"))]


def _upload_to_server(
    server_url: str,
    token: str,
    payload: dict,
) -> dict:
    endpoint = server_url.rstrip("/") + "/api/transcripts/cache"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Sync-Token": token,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Server rejected upload ({exc.code}): {body[:300]}") from exc


def sync_url(
    url: str,
    languages: list[str],
    server_url: str,
    token: str,
) -> tuple[int, int]:
    entries = _extract_video_entries(url)
    api = YouTubeTranscriptApi()
    ok = 0
    fail = 0

    for video_id, title in entries:
        label = f"{video_id} ({title})" if title else video_id
        try:
            fetched = api.fetch(video_id, languages=languages)
            segments = [
                {"text": s.text, "start": s.start, "duration": s.duration}
                for s in fetched
            ]
            full_text = " ".join(s["text"] for s in segments).strip()
            if not full_text:
                raise RuntimeError("Fetched transcript is empty.")

            payload = {
                "video_id": video_id,
                "title": title,
                "transcript": full_text,
                "segments": segments,
                "language": getattr(fetched, "language_code", None),
                "is_generated": getattr(fetched, "is_generated", None),
            }
            res = _upload_to_server(server_url, token, payload)
            print(
                f"[OK] {label} -> lang={res.get('language')}, "
                f"segments={res.get('segment_count')}, chars={len(full_text)}"
            )
            ok += 1
        except Exception as exc:
            print(f"[FAIL] {label} -> {exc}", file=sys.stderr)
            fail += 1

    return ok, fail


def main() -> int:
    _load_env_file(ENV_FILE)

    parser = argparse.ArgumentParser(
        description="Fetch YouTube transcripts locally and sync them to Morphix."
    )
    parser.add_argument("urls", nargs="+", help="One or more YouTube video or playlist URLs")
    parser.add_argument(
        "--languages",
        default=DEFAULT_LANGUAGES,
        help=f"Comma-separated preferred languages (default: {DEFAULT_LANGUAGES})",
    )
    parser.add_argument(
        "--server",
        default=os.getenv("SYNC_SERVER_URL", DEFAULT_SERVER),
        help=f"Backend base URL (default: {DEFAULT_SERVER})",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("TRANSCRIPT_SYNC_TOKEN", ""),
        help="X-Sync-Token (defaults to TRANSCRIPT_SYNC_TOKEN env var or scripts/.env.sync)",
    )
    args = parser.parse_args()

    token = args.token.strip()
    if not token:
        print(
            "Error: TRANSCRIPT_SYNC_TOKEN is not set. "
            "Set it in env, pass --token, or put it in scripts/.env.sync.",
            file=sys.stderr,
        )
        return 2

    languages = [lang.strip() for lang in args.languages.split(",") if lang.strip()]
    total_ok = 0
    total_fail = 0
    for url in args.urls:
        ok, fail = sync_url(url, languages=languages, server_url=args.server, token=token)
        total_ok += ok
        total_fail += fail

    print(f"Done: {total_ok} synced, {total_fail} failed.")
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
