import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.api import app
from app.embeddings.generator import EmbeddingGenerator
from app.generator.generator import Generator
from app.pdf.reader import read_document
from app.prompts.prompt_builder import PromptBuilder
from app.rag.chunker import create_chunks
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
        {"chunk_id": "doc.pdf:1", "page": 1, "source": "doc.pdf", "content": "o gato comeu o peixe"},
        {"chunk_id": "doc.pdf:2", "page": 1, "source": "doc.pdf", "content": "o cachorro roeu o osso"},
        {"chunk_id": "doc.pdf:3", "page": 2, "source": "doc.pdf", "content": "o gato de botas correu"},
    ]

    embedded_chunks = []
    for chunk in chunks:
        embedded_chunk = chunk.copy()
        embedded_chunk["embedding"] = fake_generator.transform(chunk["content"])
        embedded_chunks.append(embedded_chunk)

    retriever = Retriever(fake_generator)  # type: ignore[arg-type]
    results = retriever.search("gato", embedded_chunks, top_k=2)

    assert len(results) == 2
    assert results[0]["chunk_id"] in ["doc.pdf:1", "doc.pdf:3"]
    assert results[1]["chunk_id"] in ["doc.pdf:1", "doc.pdf:3"]
    assert results[0]["score"] > 0.0

    for res in results:
        assert "chunk_id" in res
        assert "page" in res
        assert "source" in res
        assert "content" in res
        assert "score" in res
        assert "embedding" not in res


def test_chunker_uses_unique_prefixed_ids() -> None:
    doc = {
        "filename": "projetos.txt",
        "pages": [{"page": 1, "content": "palavra " * 350}],
    }
    chunks = create_chunks(doc)
    assert len(chunks) == 2
    assert chunks[0]["chunk_id"] == "projetos.txt:1"
    assert chunks[1]["chunk_id"] == "projetos.txt:2"


def test_read_text_document(tmp_path: Path) -> None:
    sample = tmp_path / "notas.txt"
    sample.write_text("Projeto Energy Guard\nStack Java e Flutter.", encoding="utf-8")

    doc = read_document(str(sample))
    assert doc["filename"] == "notas.txt"
    assert doc["total_pages"] == 1
    assert "Energy Guard" in doc["pages"][0]["content"]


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


def test_prompt_builder_english_guardrails_and_history() -> None:
    builder = PromptBuilder()
    history = [
        {"role": "user", "content": "Onde ele trabalha?"},
        {"role": "assistant", "content": "Ele atua na ShrimpAI."},
    ]

    prompt = builder.build(
        question="E qual stack ele usa lá?",
        context="[Rodrigo.pdf, pág. 1]\nAtua com Java Spring Boot e React.",
        history=history,
    )
    assert "Rodrigo Sousa Sales" in prompt
    assert "Do not make up an answer" in prompt
    assert "Confidentiality:" in prompt
    assert "Recruiter: Onde ele trabalha?" in prompt
    assert "Assistant: Ele atua na ShrimpAI." in prompt
    assert "[Rodrigo.pdf, pág. 1]" in prompt

    rewrite_prompt = builder.build_rewrite_prompt("E qual stack ele usa lá?", history)
    assert "Rewritten query:" in rewrite_prompt
    assert "Recruiter: Onde ele trabalha?" in rewrite_prompt


def test_api_health_and_ask() -> None:
    client = TestClient(app)

    with patch("app.api.Repository") as mock_repo_cls:
        mock_repo_cls.return_value.count.return_value = 2
        resp = client.get("/health")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "indexed_chunks": 2}

    with patch(
        "app.api.atlas.ask_question",
        return_value={
            "answer": "Rodrigo atua na ShrimpAI [Rodrigo.pdf, pág. 1].",
            "sources": [{"source": "Rodrigo.pdf", "page": 1, "score": 0.91}],
        },
    ) as mock_ask:
        resp = client.post(
            "/ask",
            json={
                "question": "Onde ele trabalha?",
                "top_k": 3,
                "history": [{"role": "user", "content": "Quem é Rodrigo?"}],
            },
        )

    assert resp.status_code == 200
    assert resp.json()["answer"].startswith("Rodrigo atua na ShrimpAI")
    assert len(resp.json()["sources"]) == 1
    mock_ask.assert_called_once()


def test_api_rejects_oversized_history() -> None:
    client = TestClient(app)
    oversized_history = [{"role": "user", "content": f"msg {i}"} for i in range(7)]

    resp = client.post("/ask", json={"question": "Oi?", "history": oversized_history})
    assert resp.status_code == 422
