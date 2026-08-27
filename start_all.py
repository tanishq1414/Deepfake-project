import os
import sys
import subprocess
import signal
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
VENV_PYTHON = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
if not VENV_PYTHON.exists():
    VENV_PYTHON = Path(sys.executable)

def main():
    print("==================================================================")
    print("  DeepGuard: Real-Time Deepfake Detection Platform (Phase 1 MVP)  ")
    print("  SIH 2026 Project: USICT028                                     ")
    print("==================================================================")
    print("Starting Backend API (http://127.0.0.1:8000) & Frontend UI (http://localhost:5173)...")
    print("Press Ctrl+C to terminate both servers.\n")

    backend_proc = None
    frontend_proc = None

    try:
        # Start FastAPI backend
        backend_cmd = [
            str(VENV_PYTHON), "-m", "uvicorn", "backend.app.main:app",
            "--host", "127.0.0.1", "--port", "8000", "--reload"
        ]
        backend_proc = subprocess.Popen(
            backend_cmd,
            cwd=str(ROOT_DIR),
            stdout=sys.stdout,
            stderr=sys.stderr
        )

        # Start Vite frontend
        frontend_dir = ROOT_DIR / "frontend"
        frontend_cmd = ["npm.cmd", "run", "dev"] if os.name == 'nt' else ["npm", "run", "dev"]
        frontend_proc = subprocess.Popen(
            frontend_cmd,
            cwd=str(frontend_dir),
            stdout=sys.stdout,
            stderr=sys.stderr
        )

        while True:
            time.sleep(1)
            if backend_proc.poll() is not None or frontend_proc.poll() is not None:
                break

    except KeyboardInterrupt:
        print("\nStopping DeepGuard services...")
    finally:
        if backend_proc and backend_proc.poll() is None:
            backend_proc.terminate()
        if frontend_proc and frontend_proc.poll() is None:
            frontend_proc.terminate()
        print("DeepGuard services stopped cleanly.")

if __name__ == "__main__":
    main()
