import hashlib
import json
import math
import re
from typing import Optional

try:
    from langchain_ollama import OllamaEmbeddings
except ImportError:
    OllamaEmbeddings = None

DEFAULT_EMBEDDING_MODEL = "all-minilm:latest"
_FALLBACK_DIM = 128


def _fallback_embedding(text: str, dim: int = _FALLBACK_DIM) -> list[float]:
    """Deterministic local lexical vector fallback when Ollama is unavailable."""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9_+#.-]+", (text or "").lower())
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] % 2 == 0) else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def get_embedding_client(
    model: str = DEFAULT_EMBEDDING_MODEL,
    base_url: Optional[str] = None,
):
    """Return a LangChain OllamaEmbeddings client if installed, else None."""
    if OllamaEmbeddings is None:
        return None
    kwargs = {"model": model}
    if base_url:
        kwargs["base_url"] = base_url
    return OllamaEmbeddings(**kwargs)


def embed_text(
    text: str,
    model: str = DEFAULT_EMBEDDING_MODEL,
    base_url: Optional[str] = None,
) -> list[float]:
    """Generate an embedding vector for a single string with safe cloud fallback."""
    client = get_embedding_client(model=model, base_url=base_url)
    if client is not None:
        try:
            vec = client.embed_query(text)
            if vec:
                return vec
        except Exception:
            pass
    return _fallback_embedding(text)


def embed_texts(
    texts: list[str],
    model: str = DEFAULT_EMBEDDING_MODEL,
    base_url: Optional[str] = None,
) -> list[list[float]]:
    """Generate embedding vectors for a list of strings with safe cloud fallback."""
    if not texts:
        return []
    client = get_embedding_client(model=model, base_url=base_url)
    if client is not None:
        try:
            vecs = client.embed_documents(texts)
            if vecs and len(vecs) == len(texts):
                return vecs
        except Exception:
            pass
    return [_fallback_embedding(t) for t in texts]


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
