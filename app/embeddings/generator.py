import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.utils.retry import retry_call

load_dotenv()


class EmbeddingGenerator:
    """Gera embeddings de texto usando a API do Gemini (`gemini-embedding-001`)."""

    def __init__(
        self,
        model: str = "gemini-embedding-001",
        timeout_ms: int | None = None,
        max_retries: int | None = None,
    ) -> None:
        resolved_timeout = (
            timeout_ms
            if timeout_ms is not None
            else int(float(os.getenv("REQUEST_TIMEOUT_SECONDS", "60")) * 1000)
        )
        self._max_retries = (
            max_retries
            if max_retries is not None
            else int(os.getenv("GEMINI_MAX_RETRIES", "2"))
        )
        self._client = genai.Client(
            http_options=types.HttpOptions(timeout=resolved_timeout)
        )
        self._model = model

    def transform(self, text: str) -> list[float]:
        """Gera o embedding de uma consulta (query) de busca."""
        response = retry_call(
            lambda: self._client.models.embed_content(
                model=self._model,
                contents=text,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
            ),
            max_retries=self._max_retries,
        )
        return list(response.embeddings[0].values)

    def transform_many(self, texts: list[str], batch_size: int = 100) -> list[list[float]]:
        """Gera embeddings em lote para documentos indexados."""
        if not texts:
            return []

        embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = retry_call(
                lambda b=batch: self._client.models.embed_content(
                    model=self._model,
                    contents=b,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
                ),
                max_retries=self._max_retries,
            )
            embeddings.extend(list(emb.values) for emb in response.embeddings)

        return embeddings
