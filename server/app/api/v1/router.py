from fastapi import APIRouter
from app.api.v1.endpoints import health, chat, memory, voice, persona, tools, vision, setup, model_hub, sprites, sensors, llm, vrm, live2d

api_router = APIRouter()

api_router.include_router(health.router, tags=["Health"])
api_router.include_router(chat.router, tags=["Chat"])
api_router.include_router(llm.router, tags=["LLM & VRAM Guard"])
api_router.include_router(memory.router, tags=["Memories & Sessions"])
api_router.include_router(voice.router, tags=["Voice & TTS"])
api_router.include_router(model_hub.router, tags=["Model Hub"])
api_router.include_router(persona.router, tags=["Personas"])
api_router.include_router(tools.router, tags=["MCP Tools & HITL"])
api_router.include_router(vision.router, tags=["Multimodal Vision"])
api_router.include_router(setup.router, tags=["Setup & Diagnostics"])
api_router.include_router(sprites.router, tags=["Sprites"])
api_router.include_router(vrm.router, tags=["VRM Avatars"])
api_router.include_router(live2d.router, tags=["Live2D Avatars"])
api_router.include_router(sensors.router, tags=["Desktop Sensors"])
