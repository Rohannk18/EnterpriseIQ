"""Configurable text embedding providers (HuggingFace, OpenAI-compatible, or offline hash)."""

import hashlib
import math
import re
from functools import lru_cache
from typing import Protocol

from backend.config import get_settings

HASH_EMBEDDING_DIM = 384


class EmbeddingProvider(Protocol):
    """Protocol implemented by all embedding providers."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunk texts."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single user query string."""


class DeterministicHashEmbeddings:
    """Offline deterministic feature-hashing embeddings for fast tests without external downloads."""

    def __init__(self, dim: int = HASH_EMBEDDING_DIM) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        # Unigrams, bigrams, and character trigrams provide strong lexical+subword matching
        features: list[tuple[str, float]] = []
        for idx, tok in enumerate(tokens):
            features.append((f"w:{tok}", 2.0))
            if idx + 1 < len(tokens):
                features.append((f"bg:{tok}_{tokens[idx + 1]}", 1.5))
            if len(tok) >= 4:
                for pos in range(len(tok) - 2):
                    features.append((f"c3:{tok[pos:pos + 3]}", 0.4))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        else:
            vec[0] = 1.0
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
    """Instantiate and cache the configured embedding provider."""
    settings = get_settings()
    provider = settings.EMBEDDING_PROVIDER

    if provider == "hash":
        return DeterministicHashEmbeddings()

    if provider == "openai":
        if not settings.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY must be set when EMBEDDING_PROVIDER=openai.")
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.OPENAI_EMBEDDING_MODEL,
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL,
        )

    # Default: local HuggingFace sentence-transformers
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.HUGGINGFACE_EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def reset_embedding_provider_cache() -> None:
    """Clear cached embedding provider (used in tests when switching config)."""
    get_embedding_provider.cache_clear()

