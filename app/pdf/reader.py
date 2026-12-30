from pathlib import Path
import fitz

from app.pdf.cleaner import cleaner_text

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def read_pdf(file_path: str) -> dict:
    """Extrai e limpa o texto página a página de um arquivo PDF."""
    if not file_path or not file_path.strip():
        raise ValueError("File path cannot be empty")
    if not file_path.lower().endswith(".pdf"):
        raise ValueError("File must be a PDF")
    if not Path(file_path).is_file():
        raise FileNotFoundError(f"File {file_path} does not exist")

    pages = []
    filename = Path(file_path).name
    with fitz.open(file_path) as doc:
        for page_number, page in enumerate(doc, 1):
            pages.append({
                "page": page_number,
                "content": cleaner_text(page.get_text()),
            })
    return {
        "filename": filename,
        "total_pages": len(pages),
        "pages": pages,
    }


def read_text_file(file_path: str) -> dict:
    """Lê e limpa o conteúdo de um arquivo .txt ou .md."""
    if not file_path or not file_path.strip():
        raise ValueError("File path cannot be empty")

    path = Path(file_path)
    if path.suffix.lower() not in {".txt", ".md"}:
        raise ValueError("File must be a .txt or .md file")
    if not path.is_file():
        raise FileNotFoundError(f"File {file_path} does not exist")

    content = cleaner_text(path.read_text(encoding="utf-8"))
    return {
        "filename": path.name,
        "total_pages": 1,
        "pages": [{"page": 1, "content": content}] if content else [],
    }


def read_document(file_path: str) -> dict:
    """Lê um documento suportado (.pdf, .txt ou .md) para indexação."""
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        return read_pdf(file_path)
    if suffix in {".txt", ".md"}:
        return read_text_file(file_path)
    raise ValueError(f"Unsupported file type: {suffix}")
