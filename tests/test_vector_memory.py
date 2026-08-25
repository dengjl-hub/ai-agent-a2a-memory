"""Tests for Vector Memory."""
import pytest
import numpy as np
from ai_agent_a2a_memory.memory.vector_memory import (
    VectorMemory, SimpleEmbedder, cosine_similarity, MemoryEntry,
)


class TestSimpleEmbedder:
    def test_embed_dimension(self):
        emb = SimpleEmbedder(dim=128)
        vec = emb.embed("hello world")
        assert vec.shape == (128,)

    def test_embed_normalized(self):
        emb = SimpleEmbedder(dim=128)
        vec = emb.embed("hello world")
        norm = np.linalg.norm(vec)
        assert abs(norm - 1.0) < 0.01 or norm == 0.0

    def test_embed_deterministic(self):
        emb = SimpleEmbedder(dim=128)
        v1 = emb.embed("test")
        v2 = emb.embed("test")
        assert np.array_equal(v1, v2)

    def test_embed_different_texts(self):
        emb = SimpleEmbedder(dim=128)
        v1 = emb.embed("hello")
        v2 = emb.embed("world")
        assert not np.array_equal(v1, v2)

    def test_embed_batch(self):
        emb = SimpleEmbedder(dim=64)
        vecs = emb.embed_batch(["a", "b", "c"])
        assert vecs.shape == (3, 64)


class TestCosineSimilarity:
    def test_identical_vectors(self):
        v = np.array([1.0, 0.0, 0.0])
        assert cosine_similarity(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([0.0, 1.0])
        assert cosine_similarity(v1, v2) == pytest.approx(0.0)

    def test_opposite_vectors(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([-1.0, 0.0])
        assert cosine_similarity(v1, v2) == pytest.approx(-1.0)

    def test_zero_vector(self):
        v1 = np.array([0.0, 0.0])
        v2 = np.array([1.0, 0.0])
        assert cosine_similarity(v1, v2) == 0.0


class TestVectorMemory:
    def test_add_entry(self, vector_memory):
        entry = vector_memory.add("test fact", metadata={"type": "fact"})
        assert entry.id
        assert entry.content == "test fact"
        assert entry.metadata["type"] == "fact"
        assert vector_memory.count() == 1

    def test_add_many(self, vector_memory):
        entries = vector_memory.add_many([
            ("fact 1", {"type": "fact"}),
            ("fact 2", {"type": "fact"}),
            ("fact 3", {"type": "preference"}),
        ])
        assert len(entries) == 3
        assert vector_memory.count() == 3

    def test_search_returns_results(self, vector_memory):
        vector_memory.add("Python programming language for AI development")
        vector_memory.add("Java programming language for backend systems")
        vector_memory.add("Rust programming language for systems programming")
        results = vector_memory.search("Python AI", top_k=2)
        assert len(results) >= 1
        assert all(isinstance(e, MemoryEntry) for e, _ in results)

    def test_search_threshold(self, vector_memory):
        vector_memory.add("completely unrelated topic about cooking")
        results = vector_memory.search("quantum physics", top_k=5, threshold=0.9)
        assert len(results) == 0

    def test_search_metadata_filter(self, vector_memory):
        vector_memory.add("fact 1", metadata={"type": "fact", "session": "s1"})
        vector_memory.add("fact 2", metadata={"type": "preference", "session": "s1"})
        vector_memory.add("fact 3", metadata={"type": "fact", "session": "s2"})
        results = vector_memory.search("fact", top_k=10,
                                        metadata_filter={"type": "fact", "session": "s1"})
        assert len(results) == 1
        assert results[0][0].content == "fact 1"

    def test_search_updates_access_stats(self, vector_memory):
        entry = vector_memory.add("test fact")
        assert entry.access_count == 0
        vector_memory.search("test", top_k=1)
        assert entry.access_count == 1
        assert entry.last_accessed >= entry.timestamp

    def test_get_entry(self, vector_memory):
        entry = vector_memory.add("test")
        retrieved = vector_memory.get(entry.id)
        assert retrieved is not None
        assert retrieved.content == "test"

    def test_get_nonexistent(self, vector_memory):
        assert vector_memory.get("nonexistent") is None

    def test_delete_entry(self, vector_memory):
        entry = vector_memory.add("test")
        assert vector_memory.delete(entry.id) is True
        assert vector_memory.count() == 0
        assert vector_memory.delete(entry.id) is False

    def test_update_entry(self, vector_memory):
        entry = vector_memory.add("old content", metadata={"type": "fact"})
        updated = vector_memory.update(entry.id, content="new content",
                                        metadata={"importance": "high"})
        assert updated.content == "new content"
        assert updated.metadata["importance"] == "high"
        assert updated.metadata["type"] == "fact"  # preserved

    def test_update_nonexistent(self, vector_memory):
        assert vector_memory.update("nonexistent", content="test") is None

    def test_clear(self, vector_memory):
        vector_memory.add("a")
        vector_memory.add("b")
        vector_memory.clear()
        assert vector_memory.count() == 0

    def test_all_entries(self, vector_memory):
        vector_memory.add("a")
        vector_memory.add("b")
        entries = vector_memory.all_entries()
        assert len(entries) == 2

    def test_recency_boost(self, vector_memory):
        e1 = vector_memory.add("AI machine learning deep learning")
        e2 = vector_memory.add("cooking recipes food")
        # Access e2 multiple times to make it recent
        for _ in range(5):
            vector_memory.search("cooking", top_k=1)
        # With recency boost, e2 might rank higher for "AI" query
        # (even though semantically e1 is better)
        results_no_boost = vector_memory.search("AI", top_k=2, recency_boost=0.0)
        results_boost = vector_memory.search("AI", top_k=2, recency_boost=0.8)
        # At minimum, both should return results
        assert len(results_no_boost) >= 1
        assert len(results_boost) >= 1
