import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.repositories import Repository
from app.service import atlas

cors_origins_env = os.getenv("CORS_ORIGINS", "*")
allow_origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]

app = FastAPI(
    title="Atlas AI",
    description="Agente RAG de portfólio com Gemini API e PostgreSQL.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=6)


class SourceInfo(BaseModel):
    source: str
    page: int | None = None
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceInfo]


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Verifica a saúde da API e a contagem de chunks no PostgreSQL."""
    try:
        total = Repository().count()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Banco indisponível: {exc}") from exc

    return HealthResponse(status="ok", indexed_chunks=total)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Responde perguntas sobre o perfil profissional usando RAG stateless."""
    history_dicts = [msg.model_dump() for msg in payload.history]
    try:
        result = atlas.ask_question(
            query=payload.question,
            top_k=payload.top_k,
            history=history_dicts,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro ao processar pergunta: {exc}") from exc

    return AskResponse(**result)

