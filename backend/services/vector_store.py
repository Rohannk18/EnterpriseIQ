"""ChromaDB vector database wrapper with per-user and per-document metadata filtering."""

from dataclasses import dataclass, replace
from functools import lru_cache

import chromadb

from backend.config import get_settings
from backend.services.pdf_processor import DocumentChunk


@dataclass(frozen=True)
class RetrievedChunk:
    """Search result returned from ChromaDB with similarity score and metadata."""

    chunk_id: str
    document_id: int
    user_id: int
    filename: str
    page_number: int
    chunk_index: int
    chunk_text: str
    score: float


class VectorStoreService:
    """Manages persistent ChromaDB storage and isolated semantic search."""

    def __init__(self, persist_dir: str, collection_name: str) -> None:
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        """Upsert document chunks and their vector embeddings into ChromaDB."""
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        batch_size = 100
        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_embeddings = embeddings[start : start + batch_size]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch_chunks],
                embeddings=batch_embeddings,
                documents=[c.chunk_text for c in batch_chunks],
                metadatas=[
                    {
                        "chunk_id": c.chunk_id,
                        "document_id": int(c.document_id),
                        "user_id": int(c.user_id),
                        "filename": c.filename,
                        "page_number": int(c.page_number),
                        "chunk_index": int(c.chunk_index),
                    }
                    for c in batch_chunks
                ],
            )

    def delete_document_vectors(self, user_id: int, document_id: int) -> None:
        """Remove all vector records associated with a user's document."""
        self._collection.delete(
            where={
                "$and": [
                    {"user_id": {"$eq": int(user_id)}},
                    {"document_id": {"$eq": int(document_id)}},
                ]
            }
        )

    def count_document_vectors(self, user_id: int, document_id: int) -> int:
        """Return number of stored chunks for a document (useful for verification/tests)."""
        result = self._collection.get(
            where={
                "$and": [
                    {"user_id": {"$eq": int(user_id)}},
                    {"document_id": {"$eq": int(document_id)}},
                ]
            },
            include=[],
        )
        return len(result.get("ids", []))

    def query_chunks(
        self,
        query_embedding: list[float],
        user_id: int,
        top_k: int = 5,
        document_ids: list[int] | None = None,
    ) -> list[RetrievedChunk]:
        """Perform similarity search scoped strictly to the authorized user and optional document IDs."""
        conditions: list[dict] = [{"user_id": {"$eq": int(user_id)}}]
        if document_ids:
            unique_ids = [int(d) for d in dict.fromkeys(document_ids)]
            if len(unique_ids) == 1:
                conditions.append({"document_id": {"$eq": unique_ids[0]}})
            else:
                conditions.append({"document_id": {"$in": unique_ids}})

        where_filter: dict = conditions[0] if len(conditions) == 1 else {"$and": conditions}

        # Check matching vector count so ChromaDB never raises when n_results > available items
        existing = self._collection.get(where=where_filter, include=[])
        available_count = len(existing.get("ids", []))
        if available_count == 0:
            return []

        n_results = min(top_k, available_count)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (results.get("ids") or [[]])[0]
        docs_list = (results.get("documents") or [[]])[0]
        metas_list = (results.get("metadatas") or [[]])[0]
        dists_list = (results.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id", chunk_id)),
                    document_id=int(meta["document_id"]),
                    user_id=int(meta["user_id"]),
                    filename=str(meta["filename"]),
                    page_number=int(meta["page_number"]),
                    chunk_index=int(meta["chunk_index"]),
                    chunk_text=str(text),
                    score=round(similarity, 4),
                )
            )

        retrieved.sort(key=lambda item: item.score, reverse=True)
        return retrieved

    def query_keyword_chunks(
        self,
        keywords: list[str],
        user_id: int,
        top_k: int = 5,
        document_ids: list[int] | None = None,
    ) -> list[RetrievedChunk]:
        """Find exact keyword matches to supplement semantic retrieval when it misses key terms."""
        normalized_keywords = list(
            dict.fromkeys(keyword.lower() for keyword in keywords if len(keyword) >= 3)
        )
        if not normalized_keywords:
            return []

        conditions: list[dict] = [{"user_id": {"$eq": int(user_id)}}]
        if document_ids:
            unique_ids = [int(document_id) for document_id in dict.fromkeys(document_ids)]
            if len(unique_ids) == 1:
                conditions.append({"document_id": {"$eq": unique_ids[0]}})
            else:
                conditions.append({"document_id": {"$in": unique_ids}})
        where_filter: dict = conditions[0] if len(conditions) == 1 else {"$and": conditions}

        chunks_by_id: dict[str, RetrievedChunk] = {}
        matched_keywords: dict[str, set[str]] = {}
        for keyword in normalized_keywords:
            for variant in {keyword, keyword.upper(), keyword.capitalize()}:
                results = self._collection.get(
                    where=where_filter,
                    where_document={"$contains": variant},
                    include=["documents", "metadatas"],
                )
                ids = results.get("ids", [])
                documents = results.get("documents", [])
                metadatas = results.get("metadatas", [])
                for chunk_id, text, metadata in zip(ids, documents, metadatas):
                    if chunk_id not in chunks_by_id:
                        chunks_by_id[chunk_id] = RetrievedChunk(
                            chunk_id=str(metadata.get("chunk_id", chunk_id)),
                            document_id=int(metadata["document_id"]),
                            user_id=int(metadata["user_id"]),
                            filename=str(metadata["filename"]),
                            page_number=int(metadata["page_number"]),
                            chunk_index=int(metadata["chunk_index"]),
                            chunk_text=str(text),
                            score=0.0,
                        )
                    matched_keywords.setdefault(chunk_id, set()).add(keyword)

        ranked_chunks = sorted(
            chunks_by_id.items(),
            key=lambda item: (
                len(matched_keywords[item[0]]) / len(normalized_keywords),
                item[0],
            ),
            reverse=True,
        )
        return [
            replace(
                chunk,
                score=round(len(matched_keywords[chunk_id]) / len(normalized_keywords), 4),
            )
            for chunk_id, chunk in ranked_chunks[:top_k]
        ]


@lru_cache
def get_vector_store() -> VectorStoreService:
    """Return cached VectorStoreService instance."""
    settings = get_settings()
    return VectorStoreService(
        persist_dir=str(settings.chroma_path),
        collection_name=settings.CHROMA_COLLECTION_NAME,
    )


def reset_vector_store_cache() -> None:
    """Clear cached vector store (used in tests)."""
    get_vector_store.cache_clear()

