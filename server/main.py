import os
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import APP_TITLE, APP_VERSION, APP_DESCRIPTION
from app.core.lifespan import lifespan
from app.api.v1.router import api_router

app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description=APP_DESCRIPTION,
    lifespan=lifespan
)

DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:5174"
allowed_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",") if o.strip()]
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
    "/api/voice/hub/",
    "/voice/hub/",
    "/api/voice/unload",
    "/voice/unload",
    "/api/sprites/",
    "/sprites/",
    "/api/avatars/",
    "/avatars/",
    "/api/llm/",
    "/llm/",
    "/api/sensors/release-vram",
    "/sensors/release-vram",
    "/api/mcp-server/",
    "/mcp-server/",
    "/api/personas/",
    "/personas/",
)


@app.middleware("http")
async def csrf_origin_guard(request: Request, call_next):
    if request.method in ("POST", "PUT", "DELETE", "PATCH"):
        origin = (request.headers.get("origin") or "").strip().rstrip("/")
        if origin and origin not in allowed_origins:
            return JSONResponse(status_code=403, content={"detail": "Untrusted Origin blocked."})
        sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if sec_fetch_site and sec_fetch_site not in ("same-origin", "same-site", "none"):
            # Allow loopback cross-host (e.g. 127.0.0.1:5173 -> localhost:8000) only when Origin is explicitly whitelisted.
            if not (origin and origin in allowed_origins):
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
        "X-TTS-VRAM-Action",
        "Content-Disposition",
        "X-Live2D-Runtime-SHA256",
    ],
)

# Primary API endpoints prefixed with /api
app.include_router(api_router, prefix="/api")

# Root fallback route mapping for complete backward compatibility
app.include_router(api_router)

if __name__ == "__main__":
    host = os.environ.get("AMADEUS_HOST", "127.0.0.1")
    uvicorn.run("main:app", host=host, port=8000, reload=True)
