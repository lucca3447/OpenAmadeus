from fastapi import APIRouter
from app.core.config import DEFAULT_PERSONA_ID
from app.services.persona_service import list_personas, load_persona

router = APIRouter()


@router.get("/personas")
def get_personas():
    return {
        "personas": list_personas(),
        "defaultPersonaId": DEFAULT_PERSONA_ID,
    }


@router.get("/personas/{persona_id}")
def get_persona(persona_id: str):
    return load_persona(persona_id)
