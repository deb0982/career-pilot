import json
import math
from typing import Optional

from langchain_ollama import OllamaEmbeddings

DEFAULT_EMBEDDING_MODEL = "all-minilm:latest"


def get_embedding_client(
    model: str = DEFAULT_EMBEDDING_MODEL,
    base_url: Optional[str] = None,
) -> OllamaEmbeddings:
    """Return a LangChain OllamaEmbeddings client configured for local inference."""
    kwargs = {"model": model}
    if base_url:
        kwargs["base_url"] = base_url
    return OllamaEmbeddings(**kwargs)


def embed_text(
    text: str,
    model: str = DEFAULT_EMBEDDING_MODEL,
    base_url: Optional[str] = None,
) -> list[float]:
    """Generate an embedding vector for a single string."""
    client = get_embedding_client(model=model, base_url=base_url)
    return client.embed_query(text)


def embed_texts(
    texts: list[str],
    model: str = DEFAULT_EMBEDDING_MODEL,
    base_url: Optional[str] = None,
) -> list[list[float]]:
    """Generate embedding vectors for a list of strings."""
    if not texts:
        return []
    client = get_embedding_client(model=model, base_url=base_url)
    return client.embed_documents(texts)


def serialize_embedding(vector: list[float]) -> str:
    """Serialize an embedding vector to a JSON string for SQLite storage."""
    return json.dumps(vector)


def deserialize_embedding(embedding_json: str) -> list[float]:
    """Deserialize a JSON string back into a list of floats."""
    return json.loads(embedding_json)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)