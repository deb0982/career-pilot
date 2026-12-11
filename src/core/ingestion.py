import hashlib
from pathlib import Path

from src.core.database import DEFAULT_DB_PATH, execute_query, execute_write, init_db
from src.core.embeddings import DEFAULT_EMBEDDING_MODEL, embed_text, serialize_embedding

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_RESUME_DIR = PROJECT_ROOT / "data" / "raw"
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


def _chunk_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    """Split extracted text into overlapping chunks."""
    normalized = " ".join(text.split())
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = start + chunk_size
        chunks.append(normalized[start:end])
        if end >= len(normalized):
            break
        start = max(0, end - overlap)
    return chunks


def _extract_text(file_path: Path) -> str:
    """Extract plain text from .txt, .md, .pdf, or .docx files."""
    suffix = file_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if suffix == ".docx":
        from docx import Document

        doc = Document(str(file_path))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    raise ValueError(f"Unsupported resume format: {file_path.name}")


def sync_raw_resumes(
    raw_dir: Path = DEFAULT_RAW_RESUME_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> dict[str, int]:
    """Automatically ingest new or updated resume files from raw_dir into SQLite."""
    init_db(db_path=db_path)
    raw_dir.mkdir(parents=True, exist_ok=True)

    files = [
        p
        for p in sorted(raw_dir.iterdir())
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    files_synced = 0
    chunks_upserted = 0

    for file_path in files:
        raw_text = _extract_text(file_path)
        chunks = _chunk_text(raw_text)
        if not chunks:
            continue

        file_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:12]
        existing_for_file = execute_query(
            "SELECT doc_id FROM documents WHERE doc_id LIKE ?",
            (f"{file_hash}_%",),
            db_path=db_path,
        )
        if len(existing_for_file) == len(chunks):
            continue

        # Remove stale chunks from earlier versions of this same file before inserting new hash chunks
        execute_write(
            "DELETE FROM documents WHERE file_name = ?",
            (file_path.name,),
            db_path=db_path,
        )

        for idx, chunk in enumerate(chunks):
            doc_id = f"{file_hash}_{idx:04d}"
            vec = embed_text(chunk, model=embedding_model)
            execute_write(
                """
                INSERT OR REPLACE INTO documents (doc_id, file_name, doc_type, chunk_index, content, embedding_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    file_path.name,
                    "resume",
                    idx,
                    chunk,
                    serialize_embedding(vec),
                ),
                db_path=db_path,
            )
            chunks_upserted += 1

        files_synced += 1

    return {"files_synced": files_synced, "chunks_upserted": chunks_upserted}