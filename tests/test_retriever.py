"""
tests/test_retriever.py
------------------------
Unit tests for services/retriever.py and services/vector_store.py together.

We mock the Gemini API (rewrite_query) and the embedding model so tests
run fast without any network or GPU requirement.

Tests cover:
  1. VectorStore add / search / remove lifecycle
  2. Similarity threshold filtering
  3. Document filter
  4. retrieve() end-to-end with mocked dependencies
"""

import numpy as np
import pytest
from unittest.mock import patch, MagicMock

from services.vector_store import VectorStore
from config import EMBEDDING_DIMENSION


# ── Helpers ────────────────────────────────────────────────────────────────────

def random_unit_vector(seed: int = 42) -> np.ndarray:
    """Return a random L2-normalised float32 vector of EMBEDDING_DIMENSION."""
    rng = np.random.default_rng(seed)
    v = rng.random(EMBEDDING_DIMENSION).astype(np.float32)
    return v / np.linalg.norm(v)


def make_chunk(text: str, doc_name: str, page_num: int) -> dict:
    return {"text": text, "doc_name": doc_name, "page_num": page_num}


# ══════════════════════════════════════════════════════════════════════════════
# VectorStore tests
# ══════════════════════════════════════════════════════════════════════════════

class TestVectorStore:

    def test_initial_state_is_empty(self):
        vs = VectorStore()
        assert vs.is_empty
        assert vs.total_chunks == 0

    def test_add_chunks_and_search(self):
        """Adding chunks and searching should return results above threshold."""
        vs = VectorStore()
        vec = random_unit_vector(1)

        chunk = make_chunk("Machine learning overview", "doc.pdf", 1)
        vs.add_chunks([chunk], np.array([vec]))

        # Searching with the exact same vector should give similarity ≈ 1.0
        results = vs.search(vec, top_k=1, threshold=0.0)

        assert len(results) == 1
        assert results[0]["text"] == "Machine learning overview"
        assert results[0]["score"] > 0.99

    def test_threshold_filters_low_scores(self):
        """Results below the threshold should be excluded."""
        vs = VectorStore()
        # Add a chunk with vector pointing in one direction
        v1 = random_unit_vector(10)
        vs.add_chunks([make_chunk("AI text", "a.pdf", 1)], np.array([v1]))

        # Search with a very different vector (low similarity)
        v_different = random_unit_vector(99)
        results = vs.search(v_different, top_k=5, threshold=0.99)

        # With threshold 0.99, the dissimilar chunk should NOT appear
        assert len(results) == 0

    def test_empty_store_returns_no_results(self):
        vs = VectorStore()
        results = vs.search(random_unit_vector(), top_k=5, threshold=0.0)
        assert results == []

    def test_document_list(self):
        vs = VectorStore()
        vs.add_chunks([make_chunk("text", "alpha.pdf", 1)], np.array([random_unit_vector(1)]))
        vs.add_chunks([make_chunk("text", "beta.pdf", 1)], np.array([random_unit_vector(2)]))

        docs = vs.get_document_list()
        assert "alpha.pdf" in docs
        assert "beta.pdf" in docs

    def test_remove_document(self):
        """After removing a document, its chunks should not appear in search."""
        vs = VectorStore()

        v1 = random_unit_vector(1)
        v2 = random_unit_vector(2)

        vs.add_chunks([make_chunk("Alpha content", "alpha.pdf", 1)], np.array([v1]))
        vs.add_chunks([make_chunk("Beta content", "beta.pdf", 1)], np.array([v2]))

        vs.remove_document("alpha.pdf")

        assert "alpha.pdf" not in vs.get_document_list()
        assert "beta.pdf" in vs.get_document_list()
        assert vs.total_chunks == 1

    def test_remove_nonexistent_document_is_safe(self):
        """Removing a document that doesn't exist should not raise any error."""
        vs = VectorStore()
        vs.remove_document("ghost.pdf")   # should not raise

    def test_doc_filter(self):
        """doc_filter should exclude results from unselected documents."""
        vs = VectorStore()
        # Use the SAME vector for both chunks so both have high similarity
        v = random_unit_vector(1)
        vs.add_chunks([make_chunk("Alpha text", "alpha.pdf", 1)], np.array([v]))
        vs.add_chunks([make_chunk("Beta text", "beta.pdf", 1)], np.array([v]))

        results = vs.search(v, top_k=5, threshold=0.0, doc_filter={"alpha.pdf"})

        assert all(r["doc_name"] == "alpha.pdf" for r in results)

    def test_multiple_chunks_ranking(self):
        """The most similar chunk should be ranked first."""
        vs = VectorStore()
        query_vec = random_unit_vector(0)

        # v_close is exactly the query vector → score ≈ 1.0
        v_close = query_vec.copy()
        # v_far is orthogonal → score ≈ 0.0
        v_far = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
        v_far[0] = 1.0
        if abs(np.dot(query_vec, v_far)) > 0.5:
            v_far = np.zeros(EMBEDDING_DIMENSION, dtype=np.float32)
            v_far[-1] = 1.0

        vs.add_chunks(
            [make_chunk("Close chunk", "doc.pdf", 1)],
            np.array([v_close]),
        )
        vs.add_chunks(
            [make_chunk("Far chunk", "doc.pdf", 2)],
            np.array([v_far]),
        )

        results = vs.search(query_vec, top_k=2, threshold=0.0)
        assert len(results) >= 1
        # First result should be the closer one
        assert results[0]["text"] == "Close chunk"


# ══════════════════════════════════════════════════════════════════════════════
# retrieve() integration tests (with mocked embeddings + Gemini)
# ══════════════════════════════════════════════════════════════════════════════

class TestRetrieve:

    def _make_store_with_chunk(self, text: str, vec: np.ndarray) -> VectorStore:
        vs = VectorStore()
        vs.add_chunks([make_chunk(text, "test.pdf", 1)], np.array([vec]))
        return vs

    @patch("services.retriever.rewrite_query", return_value="standalone question")
    @patch("services.retriever.embed_query")
    def test_retrieve_returns_chunks(self, mock_embed, mock_rewrite):
        """retrieve() should return chunks when the store has a matching vector."""
        from services.retriever import retrieve

        vec = random_unit_vector(5)
        mock_embed.return_value = vec

        vs = self._make_store_with_chunk("Relevant text about AI.", vec)
        chunks, standalone = retrieve("what is AI?", [], vs, top_k=1, threshold=0.0)

        assert len(chunks) >= 1
        assert standalone == "standalone question"

    @patch("services.retriever.rewrite_query", return_value="some question")
    @patch("services.retriever.embed_query")
    def test_retrieve_empty_store(self, mock_embed, mock_rewrite):
        """retrieve() on an empty store should return empty list."""
        from services.retriever import retrieve

        mock_embed.return_value = random_unit_vector()
        vs = VectorStore()   # empty

        chunks, _ = retrieve("anything", [], vs)
        assert chunks == []

    @patch("services.retriever.rewrite_query", return_value="standalone")
    @patch("services.retriever.embed_query")
    def test_retrieve_respects_threshold(self, mock_embed, mock_rewrite):
        """retrieve() should return no results when threshold is too high."""
        from services.retriever import retrieve

        vec = random_unit_vector(7)
        mock_embed.return_value = random_unit_vector(99)  # different from stored

        vs = self._make_store_with_chunk("Some text", vec)
        chunks, _ = retrieve("question", [], vs, top_k=5, threshold=0.99)

        assert chunks == []

    @patch("services.retriever.rewrite_query")
    def test_rewrite_query_called_with_history(self, mock_rewrite):
        """rewrite_query should be called when there is conversation history."""
        mock_rewrite.return_value = "rewritten"

        # Patch embed_query too so we don't hit the real model
        query_vec = random_unit_vector()
        with patch("services.retriever.embed_query", return_value=query_vec):
            from services.retriever import retrieve

            # Use a NON-EMPTY store so retrieve() doesn't exit early
            vs = VectorStore()
            vs.add_chunks(
                [make_chunk("some text", "test.pdf", 1)],
                np.array([query_vec]),
            )

            history = [{"role": "user", "content": "previous question"}]
            retrieve("follow up", history, vs)

        mock_rewrite.assert_called_once()
