from typing import Any

from src.core.database import DEFAULT_DB_PATH, execute_query, init_db
from src.core.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    cosine_similarity,
    deserialize_embedding,
    embed_text,
)


def retrieve_relevant_chunks(
    query: str,
    top_k: int = 5,
    min_score: float = 0.0,
    model: str = DEFAULT_EMBEDDING_MODEL,
    db_path=DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return top-k most similar document chunks from SQLite for a query."""
    if not query.strip():
        return []

    init_db(db_path=db_path)
    query_vec = embed_text(query, model=model)
    rows = execute_query(
        """
        SELECT doc_id, file_name, doc_type, chunk_index, content, embedding_json
        FROM documents
        WHERE embedding_json IS NOT NULL
        """,
        db_path=db_path,
    )

    scored: list[dict[str, Any]] = []
    for row in rows:
        vec = deserialize_embedding(row["embedding_json"])
        score = cosine_similarity(query_vec, vec)
        if score >= min_score:
            scored.append(
                {
                    "doc_id": row["doc_id"],
                    "file_name": row["file_name"],
                    "doc_type": row["doc_type"],
                    "chunk_index": row["chunk_index"],
                    "content": row["content"],
                    "similarity_score": round(score, 4),
                }
            )

    scored.sort(key=lambda item: item["similarity_score"], reverse=True)
    return scored[:top_k]