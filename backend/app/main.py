import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from backend.app.config import UPLOAD_DIR, SAMPLES_DIR
from backend.app.api.routes import router as api_router

app = FastAPI(
    title="DeepGuard — Real-Time Deepfake Detection Platform",
    description="Phase 1 MVP API: Stage 1 Human/AV Consistency, Stage 2 Media Forensics, Stage 3 Stream Metadata, and Risk Fusion",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount uploads directory for static evidence image serving
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")
app.mount("/samples-media", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

# Mount API router
app.include_router(api_router, prefix="/api")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
