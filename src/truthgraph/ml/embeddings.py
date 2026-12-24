from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Protocol, runtime_checkable

from truthgraph.db.models import EMBEDDING_DIM

_TOKEN_RE = re.compile(r"\w+")
_DEFAULT_BGE_MODEL = "BAAI/bge-small-en-v1.5"


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Contract implemented by local dense text embedding providers."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input string in input order."""
        ...


class BGEEmbeddingProvider:
    """Local sentence-transformers embedding provider defaulting to BAAI/bge-small-en-v1.5."""

    def __init__(
        self,
        model_name: str = _DEFAULT_BGE_MODEL,
        *,
        normalize_embeddings: bool = True,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "BGEEmbeddingProvider requires the optional ML dependencies. "
                "Install them with: pip install -e '.[ml]'"
            ) from exc

        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self._model_cls: Any = SentenceTransformer
        self._model: Any = None

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using the lazily loaded local SentenceTransformer model."""
        if not texts:
            return []
        if self._model is None:
            self._model = self._model_cls(self.model_name)
        encoded = self._model.encode(texts, normalize_embeddings=self.normalize_embeddings)
        return [
            vec.tolist() if hasattr(vec, "tolist") else [float(val) for val in vec]
            for vec in encoded
        ]


class HashFakeEmbeddingProvider:
    """Deterministic SHA-256 token-hashed unit-vector embedder for dependency-free tests."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return deterministic L2-normalized vectors preserving lexical overlap."""
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            tokens = [f"__raw__:{text}"]

        vec = [0.0] * self.dim
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(val * val for val in vec))
        if norm == 0.0:
            # Cancellation fallback: hash the entire string directly to keep unit norm.
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            vec[idx] = 1.0
            return vec
        return [val / norm for val in vec]
