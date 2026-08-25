"""Vector memory store for semantic retrieval.

Provides a simple in-memory vector store with cosine similarity search.
Uses a hash-based embedding by default (no external API needed), with
optional API-based embedding for production use.

This is the semantic memory layer: stores facts, preferences, and
important information as vectors for retrieval by similarity.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class MemoryEntry:
    """A single entry in the vector memory store."""
    id: str
    content: str
    vector: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    access_count: int = 0
    last_accessed: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
            "access_count": self.access_count,
            "last_accessed": self.last_accessed,
        }


class SimpleEmbedder:
    """Hash-based text embedder for offline use.

    Produces deterministic fixed-dimensional vectors using character n-gram
    hashing. Not as good as real embeddings, but requires no API calls and
    works offline. Good enough for demonstration and testing.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        """Embed text into a fixed-dimensional vector."""
        vec = np.zeros(self.dim, dtype=np.float32)
        text = text.lower().strip()

        # Character trigrams + word unigrams
        tokens = self._tokenize(text)
        for token in tokens:
            h = hashlib.md5(token.encode("utf-8")).hexdigest()
            idx = int(h[:8], 16) % self.dim
            sign = 1.0 if int(h[8], 16) % 2 == 0 else -1.0
            vec[idx] += sign

        # Normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed(t) for t in texts])

    def _tokenize(self, text: str) -> list[str]:
        """Generate character trigrams and word tokens."""
        tokens = []
        # Word tokens
        words = re.findall(r"\w+", text)
        tokens.extend(words)
        # Character trigrams (for sub-word info)
        padded = f" {text} "
        for i in range(len(padded) - 2):
            tokens.append(padded[i:i+3])
        return tokens


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


class VectorMemory:
    """In-memory vector store for semantic memory retrieval.

    Stores memory entries with their embedding vectors and supports
    similarity search, metadata filtering, and recency boosting.
    """

    def __init__(self, dim: int = 384, embedder: Optional[SimpleEmbedder] = None):
        self.dim = dim
        self.embedder = embedder or SimpleEmbedder(dim=dim)
        self._entries: dict[str, MemoryEntry] = {}

    def add(
        self, content: str, metadata: Optional[dict[str, Any]] = None,
        entry_id: Optional[str] = None,
    ) -> MemoryEntry:
        """Add a memory entry."""
        eid = entry_id or str(uuid.uuid4())
        vector = self.embedder.embed(content)
        entry = MemoryEntry(
            id=eid,
            content=content,
            vector=vector,
            metadata=metadata or {},
        )
        self._entries[eid] = entry
        return entry

    def add_many(self, items: list[tuple[str, dict[str, Any]]]) -> list[MemoryEntry]:
        """Add multiple entries. items: list of (content, metadata) tuples."""
        return [self.add(content, meta) for content, meta in items]

    def search(
        self, query: str, top_k: int = 5,
        threshold: float = 0.0,
        metadata_filter: Optional[dict[str, Any]] = None,
        recency_boost: float = 0.0,
    ) -> list[tuple[MemoryEntry, float]]:
        """Search for similar memory entries.

        Args:
            query: Search query text.
            top_k: Number of results to return.
            threshold: Minimum similarity score (0-1).
            metadata_filter: Only return entries matching these metadata values.
            recency_boost: Weight for recency (0 = no boost, 1 = strong boost).
                            Recent entries get a boost proportional to their age.
        """
        if not self._entries:
            return []

        query_vec = self.embedder.embed(query)
        now = time.time()
        results = []

        for entry in self._entries.values():
            # Metadata filter
            if metadata_filter:
                if not all(entry.metadata.get(k) == v for k, v in metadata_filter.items()):
                    continue

            sim = cosine_similarity(query_vec, entry.vector)

            # Recency boost: entries accessed more recently get a small boost
            if recency_boost > 0:
                age_hours = max(0, (now - entry.last_accessed) / 3600)
                recency_factor = math.exp(-age_hours / 24)  # half-life ~16 hours
                sim = sim * (1 - recency_boost) + recency_factor * recency_boost

            if sim >= threshold:
                results.append((entry, sim))

        # Sort by similarity descending
        results.sort(key=lambda x: x[1], reverse=True)

        # Update access stats for returned entries
        for entry, _ in results[:top_k]:
            entry.access_count += 1
            entry.last_accessed = now

        return results[:top_k]

    def get(self, entry_id: str) -> Optional[MemoryEntry]:
        return self._entries.get(entry_id)

    def delete(self, entry_id: str) -> bool:
        if entry_id in self._entries:
            del self._entries[entry_id]
            return True
        return False

    def update(self, entry_id: str, content: Optional[str] = None,
               metadata: Optional[dict[str, Any]] = None) -> Optional[MemoryEntry]:
        entry = self._entries.get(entry_id)
        if not entry:
            return None
        if content is not None:
            entry.content = content
            entry.vector = self.embedder.embed(content)
        if metadata is not None:
            entry.metadata.update(metadata)
        return entry

    def count(self) -> int:
        return len(self._entries)

    def all_entries(self) -> list[MemoryEntry]:
        return list(self._entries.values())

    def clear(self):
        self._entries.clear()
