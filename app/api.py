import asyncio
from contextlib import asynccontextmanager
import os
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.repositories import Repository
from app.service import atlas

DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8000"
RATE_LIMIT_ASK = os.getenv("RATE_LIMIT_ASK", "10/minute")
REQUEST_TIMEOUT_SECONDS = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "60"))

BOT_CANCEL_MESSAGE = (
    "Atividade automatizada ou excesso de requisições detectado. "
    "O chat foi encerrado por segurança. Tente novamente mais tarde."
)

cors_origins_env = os.getenv("CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
allow_origins = [
    origin.strip()
    for origin in cors_origins_env.split(",")
    if origin.strip() and origin.strip() != "*"
]
if not allow_origins:
    allow_origins = DEFAULT_CORS_ORIGINS.split(",")

limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Sincroniza novos documentos em data/ na inicialização para não travar a 1ª requisição."""
    try:
        newly_indexed = await asyncio.to_thread(atlas.sync_knowledge_base)
        if newly_indexed:
            print(f"Base sincronizada no startup: {newly_indexed} novos chunks indexados.")
    except Exception as exc:
        print(f"Aviso ao sincronizar base no startup: {exc}")
    yield


app = FastAPI(
    title="Atlas AI",
    description="Agente RAG de portfólio com Gemini API e PostgreSQL.",
    version="0.3.1",
    lifespan=lifespan,
)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={"detail": BOT_CANCEL_MESSAGE, "chat_cancelled": True},
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class AskRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "question": "Quem é Rodrigo e quais projetos ele desenvolveu?",
                "top_k": 3,
                "history": [],
            }
        }
    )

    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=6)
    # Campo honeypot: usuários reais nunca preenchem; bots que preenchem tudo são bloqueados.
    website: str | None = Field(default=None, max_length=200)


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
@limiter.limit(RATE_LIMIT_ASK)
async def ask(request: Request, payload: AskRequest) -> AskResponse | JSONResponse:
    """Responde perguntas sobre o perfil profissional usando RAG stateless."""
    if payload.website:
        return JSONResponse(
            status_code=403,
            content={"detail": BOT_CANCEL_MESSAGE, "chat_cancelled": True},
        )

    history_dicts = [msg.model_dump() for msg in payload.history]
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(
                atlas.ask_question,
                query=payload.question,
                top_k=payload.top_k,
                history=history_dicts,
            ),
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Tempo limite de resposta excedido. Tente novamente em instantes.",
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erro ao processar pergunta: {exc}") from exc

    return AskResponse(**result)
