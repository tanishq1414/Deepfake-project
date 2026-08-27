import subprocess
import sys
import os

def start_services():
    print("================================================================")
    print("  DeepGuard: Real-Time Deepfake Detection Platform (Phase 1 MVP)")
    print("  SIH 2026 USICT028")
    print("================================================================")
    print("Starting FastAPI Backend on http://127.0.0.1:8000 ...")

    import uvicorn
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000, reload=True)

if __name__ == "__main__":
    start_services()
