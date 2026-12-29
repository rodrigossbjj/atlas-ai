import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.embeddings.generator import EmbeddingGenerator
from app.generator.generator import Generator
from app.rag.retrieval import Retriever


class FakeEmbeddingGenerator:
    """Gerador determinístico para testar o Retriever sem chamadas de rede."""

    def transform(self, text: str) -> list[float]:
        if "gato" in text:
            return [1.0, 0.0]
        if "cachorro" in text:
            return [0.0, 1.0]
        return [0.5, 0.5]


def test_cosine_similarity() -> None:
    retriever = Retriever(FakeEmbeddingGenerator())  # type: ignore[arg-type]

    assert math.isclose(retriever.cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)
    assert math.isclose(retriever.cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
    assert retriever.cosine_similarity([1.0, 2.0, 3.0], [0.0, 0.0, 0.0]) == 0.0
    assert math.isclose(retriever.cosine_similarity([1.0, 2.0], [2.0, 3.0]), 8.0 / math.sqrt(65.0))


def test_retriever_search() -> None:
    fake_generator = FakeEmbeddingGenerator()
    chunks = [
        {"chunk_id": 1, "page": 1, "source": "doc.pdf", "content": "o gato comeu o peixe"},
        {"chunk_id": 2, "page": 1, "source": "doc.pdf", "content": "o cachorro roeu o osso"},
        {"chunk_id": 3, "page": 2, "source": "doc.pdf", "content": "o gato de botas correu"},
    ]

    embedded_chunks = []
    for chunk in chunks:
        embedded_chunk = chunk.copy()
        embedded_chunk["embedding"] = fake_generator.transform(chunk["content"])
        embedded_chunks.append(embedded_chunk)

    retriever = Retriever(fake_generator)  # type: ignore[arg-type]
    results = retriever.search("gato", embedded_chunks, top_k=2)

    assert len(results) == 2
    assert results[0]["chunk_id"] in [1, 3]
    assert results[1]["chunk_id"] in [1, 3]
    assert results[0]["score"] > 0.0

    for res in results:
        assert "chunk_id" in res
        assert "page" in res
        assert "source" in res
        assert "content" in res
        assert "score" in res
        assert "embedding" not in res


def test_gemini_embedding_generator() -> None:
    mock_client = MagicMock()
    mock_client.models.embed_content.side_effect = [
        SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])]),
        SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[0.4, 0.5, 0.6]),
                SimpleNamespace(values=[0.7, 0.8, 0.9]),
            ]
        ),
    ]

    with patch("app.embeddings.generator.genai.Client", return_value=mock_client):
        generator = EmbeddingGenerator()
        query_vec = generator.transform("pergunta de teste")
        doc_vecs = generator.transform_many(["texto 1", "texto 2"])

    assert query_vec == [0.1, 0.2, 0.3]
    assert doc_vecs == [[0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    assert generator.transform_many([]) == []


def test_gemini_text_generator() -> None:
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(output_text="Resposta gerada")

    with patch("app.generator.generator.genai.Client", return_value=mock_client):
        generator = Generator()
        response = generator.generate("Explique o documento")

    assert response == "Resposta gerada"
    mock_client.interactions.create.assert_called_once_with(
        model="gemini-helium",
        input="Explique o documento",
        store=False,
    )
