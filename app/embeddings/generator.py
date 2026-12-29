from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


class EmbeddingGenerator:
    """Gera embeddings de texto usando a API do Gemini (`gemini-embedding-001`)."""

    def __init__(self, model: str = "gemini-embedding-001") -> None:
        self._client = genai.Client()
        self._model = model

    def transform(self, text: str) -> list[float]:
        """Gera o embedding de uma consulta (query) de busca."""
        response = self._client.models.embed_content(
            model=self._model,
            contents=text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        return list(response.embeddings[0].values)

    def transform_many(self, texts: list[str], batch_size: int = 100) -> list[list[float]]:
        """Gera embeddings em lote para documentos indexados."""
        if not texts:
            return []

        embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = self._client.models.embed_content(
                model=self._model,
                contents=batch,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            embeddings.extend(list(emb.values) for emb in response.embeddings)

        return embeddings
