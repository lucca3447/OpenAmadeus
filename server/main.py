import os
import signal
import threading
from pathlib import Path
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import APP_TITLE, APP_VERSION, APP_DESCRIPTION, REPO_ROOT
from app.core.lifespan import lifespan
from app.api.v1.router import api_router

app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description=APP_DESCRIPTION,
    lifespan=lifespan
)

DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173,http://127.0.0.1:5173,"
    "http://tauri.localhost,https://tauri.localhost,tauri://localhost"
)
allowed_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",") if o.strip()]
extra_origin = (os.environ.get("AMADEUS_FRONTEND_ORIGIN") or "").strip().rstrip("/")
if extra_origin and extra_origin not in allowed_origins:
    allowed_origins.append(extra_origin)
_SIMPLE_FORM_PREFIXES = ("application/x-www-form-urlencoded", "multipart/form-data", "text/plain")
_CSRF_ACTION_PREFIXES = (
    "/api/tools/approvals/",
    "/tools/approvals/",
    "/api/affect/reset",
    "/affect/reset",
    "/api/metrics/reset",
    "/metrics/reset",
    "/api/sessions/",
    "/sessions/",
    "/api/setup/",
    "/setup/",
    "/api/sprites/",
    "/sprites/",
    "/api/voice/hub/",
    "/voice/hub/",
    "/api/system/shutdown",
)


@app.middleware("http")
async def csrf_origin_guard(request: Request, call_next):
    if request.method in ("POST", "PUT", "DELETE", "PATCH"):
        origin = (request.headers.get("origin") or "").strip().rstrip("/")
        if origin and origin not in allowed_origins:
            return JSONResponse(status_code=403, content={"detail": "Untrusted Origin blocked."})
        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sec_fetch_site and sec_fetch_site not in ("same-origin", "same-site", "none"):
            return JSONResponse(status_code=403, content={"detail": "Cross-site mutation blocked."})
        path = request.url.path
        if any(path.startswith(p) for p in _CSRF_ACTION_PREFIXES):
            ctype = (request.headers.get("content-type") or "").strip().lower()
            if any(ctype.startswith(prefix) for prefix in _SIMPLE_FORM_PREFIXES):
                return JSONResponse(status_code=403, content={"detail": "Simple-form Content-Type blocked."})
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Audio-Format",
        "X-Sample-Rate",
        "X-TTS-Engine",
        "X-TTS-Fallback",
        "X-TTS-Mode",
        "X-TTS-Handshake-Ms",
        "X-TTS-Remote-Stale",
    ],
)


@app.post("/api/system/shutdown")
async def graceful_desktop_shutdown(request: Request):
    """Loopback-only graceful shutdown hook invoked by the Tauri v2 desktop sidecar manager."""
    client_host = (request.client.host if request.client else "") or ""
    if client_host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(status_code=403, detail="Shutdown endpoint is loopback-only.")

    def _trigger_exit():
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Timer(0.15, _trigger_exit).start()
    return {"status": "shutting_down"}


# Primary API endpoints prefixed with /api
app.include_router(api_router, prefix="/api")

# Root fallback route mapping for complete backward compatibility
app.include_router(api_router)

# Optional static frontend serving for portable Start-Amadeus.bat mode
if os.environ.get("AMADEUS_SERVE_DIST", "0").strip().lower() in ("1", "true", "yes"):
    dist_dir = Path(os.environ.get("AMADEUS_DIST_DIR") or str(REPO_ROOT / "dist"))
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend_dist")

if __name__ == "__main__":
    host = os.environ.get("AMADEUS_HOST", "127.0.0.1")
    port = int(os.environ.get("AMADEUS_PORT", "8000"))
    desktop_mode = os.environ.get("AMADEUS_DESKTOP", "0").strip().lower() in ("1", "true", "yes")
    uvicorn.run("main:app", host=host, port=port, reload=not desktop_mode)
