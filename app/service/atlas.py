import os
from typing import Any

from app.embeddings.generator import EmbeddingGenerator
from app.generator import Generator
from app.pdf.reader import read_pdf
from app.prompts import PromptBuilder
from app.rag.chunker import create_chunks
from app.rag.retrieval import Retriever
from app.repositories import Repository

DEFAULT_PDF_PATH = "data/pdfs/Rodrigo.pdf"


def build_index(pdf_path: str) -> tuple[list[dict], EmbeddingGenerator]:
    """Lê o PDF, gera os embeddings e persiste os chunks no PostgreSQL."""
    document = read_pdf(pdf_path)
    chunks = create_chunks(document)

    embedding_generator = EmbeddingGenerator()
    texts = [chunk["content"] for chunk in chunks]
    embeddings = embedding_generator.transform_many(texts)

    embedded_chunks = []
    repository = Repository()

    for chunk, embedding in zip(chunks, embeddings):
        embedded = chunk.copy()
        embedded["embedding"] = embedding
        embedded_chunks.append(embedded)

        repository.save_chunk(
            chunk_id=embedded["chunk_id"],
            page=embedded["page"],
            source=embedded["source"],
            content=embedded["content"],
            embedding=embedding,
        )

    return embedded_chunks, embedding_generator


def search(
    query: str,
    embedded_chunks: list[dict],
    generator: EmbeddingGenerator,
    top_k: int,
) -> list[dict]:
    """Executa a busca de similaridade e retorna os top_k resultados."""
    retriever = Retriever(generator)
    return retriever.search(query, embedded_chunks, top_k=top_k)


def _format_context(results: list[dict]) -> str:
    blocks = []
    for result in results:
        source = result.get("source") or "documento"
        page = result.get("page")
        header = f"[{source}, pág. {page}]" if page is not None else f"[{source}]"
        blocks.append(f"{header}\n{result['content']}")
    return "\n\n".join(blocks)


def ask_question(
    query: str,
    top_k: int = 3,
    history: list[dict[str, str]] | None = None,
    pdf_path: str | None = DEFAULT_PDF_PATH,
) -> dict[str, Any]:
    """Executa o pipeline RAG completo e retorna a resposta junto com as fontes."""
    repository = Repository()

    if repository.count() == 0:
        if not pdf_path or not os.path.exists(pdf_path):
            raise FileNotFoundError(
                "Nenhum chunk indexado no banco e o PDF padrão não foi encontrado."
            )
        embedded_chunks, generator = build_index(pdf_path)
    else:
        embedded_chunks = repository.get_all_chunks()
        generator = EmbeddingGenerator()

    prompt_builder = PromptBuilder()
    llm_generator = Generator()

    search_query = query
    if history:
        rewrite_prompt = prompt_builder.build_rewrite_prompt(query, history)
        rewritten = llm_generator.generate(rewrite_prompt).strip()
        if rewritten:
            search_query = rewritten

    results = search(search_query, embedded_chunks, generator, top_k)
    context = _format_context(results)

    prompt = prompt_builder.build(question=query, context=context, history=history)
    answer = llm_generator.generate(prompt=prompt)

    sources = [
        {
            "source": r.get("source") or "documento",
            "page": r.get("page"),
            "score": round(float(r.get("score", 0.0)), 4),
        }
        for r in results
    ]
    return {"answer": answer, "sources": sources}


def atlas_service(path: str, query: str, top_k: int = 3) -> str:
    """Ponto de entrada usado pela CLI."""
    result = ask_question(query=query, top_k=top_k, pdf_path=path)
    return result["answer"]
