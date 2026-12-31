import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.lecture import router as lecture_router
from app.api.routes.playlist import router as playlist_router
from app.api.routes.transcripts import router as transcripts_router
from app.api.routes.videos import router as videos_router

app = FastAPI(
    title="YouTube Study Helper API",
    version="0.1.0",
)

_default_origins = (
    "https://summarizer.morphix.in,"
    "https://video-summarizer.morphix.in,"
    "https://youtube-study-helper.vercel.app,"
    "http://localhost:5173,"
    "http://127.0.0.1:5173,"
    "http://localhost:5174,"
    "http://127.0.0.1:5174"
)
_cors_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", _default_origins).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(videos_router)
app.include_router(transcripts_router)
app.include_router(lecture_router)
app.include_router(playlist_router)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}
