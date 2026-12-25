import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.routers import generate, recognize, structure
from app.services.htr_service import HTRService
from app.services.llm_service import LLMService

logging.basicConfig(level=logging.INFO)

settings = get_settings()

app = FastAPI(title="Notebook AI Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.state.htr_service = HTRService(
    model_dir=settings.htr_model_dir,
    beam_width=settings.beam_width,
    lex_margin=settings.lex_margin,
    lex_max_edit=settings.lex_max_edit,
    lex_min_len=settings.lex_min_len,
)
app.state.llm_service = LLMService(
    api_key=settings.anthropic_api_key,
    model=settings.anthropic_model,
)

app.include_router(recognize.router)
app.include_router(structure.router)
app.include_router(generate.router)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "htr_model_loaded": app.state.htr_service.available,
        "llm_configured": app.state.llm_service.available,
    }
