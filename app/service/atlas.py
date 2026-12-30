from pathlib import Path
from typing import Any

from app.embeddings.generator import EmbeddingGenerator
from app.generator import Generator
from app.pdf.reader import SUPPORTED_EXTENSIONS, read_document
from app.prompts import PromptBuilder
from app.rag.chunker import create_chunks
from app.rag.retrieval import Retriever
from app.repositories import Repository

DEFAULT_DATA_DIR = "data"


def build_index(file_path: str) -> tuple[list[dict], EmbeddingGenerator]:
    """Lê um documento (.pdf, .txt, .md), gera os embeddings e persiste os chunks no PostgreSQL."""
    document = read_document(file_path)
    chunks = create_chunks(document)

    embedding_generator = EmbeddingGenerator()
    if not chunks:
        return [], embedding_generator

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


def sync_knowledge_base(data_dir: str = DEFAULT_DATA_DIR) -> int:
    """Indexa automaticamente novos arquivos (.pdf, .txt, .md) em data/ sem duplicar os já salvos."""
    base_path = Path(data_dir)
    if not base_path.exists():
        return 0

    repository = Repository()
    indexed_sources = repository.get_indexed_sources()

    files = sorted(
        p for p in base_path.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    newly_indexed = 0
    for file_path in files:
        if file_path.name in indexed_sources:
            continue
        embedded_chunks, _ = build_index(str(file_path))
        newly_indexed += len(embedded_chunks)
        indexed_sources.add(file_path.name)

    return newly_indexed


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
    pdf_path: str | None = None,
) -> dict[str, Any]:
    """Executa o pipeline RAG completo e retorna a resposta junto com as fontes."""
    repository = Repository()

    if pdf_path:
        target = Path(pdf_path)
        if not target.is_file():
            raise FileNotFoundError(f"Arquivo não encontrado: {pdf_path}")
        if target.name not in repository.get_indexed_sources():
            build_index(str(target))
    else:
        sync_knowledge_base(DEFAULT_DATA_DIR)

    embedded_chunks = repository.get_all_chunks()
    if not embedded_chunks:
        raise FileNotFoundError(
            "Nenhum documento indexado no banco. Adicione arquivos .pdf, .txt ou .md em data/."
        )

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
