from fastapi import FastAPI

from app.api.routes.lecture import router as lecture_router
from app.api.routes.playlist import router as playlist_router
from app.api.routes.transcripts import router as transcripts_router
from app.api.routes.videos import router as videos_router

app = FastAPI(
    title="YouTube Study Helper API",
    version="0.1.0",
)

app.include_router(videos_router)
app.include_router(transcripts_router)
app.include_router(lecture_router)
app.include_router(playlist_router)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}
