"""
services/vector_store.py
-------------------------
Step 3 of the RAG pipeline: store embeddings in FAISS and search them.

WHAT IS FAISS? (simple explanation)
  FAISS (Facebook AI Similarity Search) is a library that lets you store
  millions of vectors and find the most similar ones to a query vector in
  milliseconds.

  Think of it like a very smart index for a library: instead of searching
  by book title, you search by *meaning*, and FAISS instantly returns the
  most relevant pages.

HOW DOES SIMILARITY WORK HERE?
  We use IndexFlatIP — "IP" stands for Inner Product.
  Because all our vectors are L2-normalised (length = 1), inner product
  equals cosine similarity, ranging from:
    1.0 = identical meaning
    0.0 = unrelated
   -1.0 = opposite meaning (rare in practice)

WHY STORE EMBEDDINGS AS WELL AS CHUNKS?
  FAISS does not support deleting individual vectors.  To remove a document,
  we must rebuild the entire index from scratch.  Storing the original
  embeddings alongside the chunks lets us do this without re-running the
  slow embedding model.
"""

import numpy as np
import faiss

from config import EMBEDDING_DIMENSION, TOP_K, SIMILARITY_THRESHOLD


class VectorStore:
    """
    FAISS-backed vector store with chunk metadata and document-level removal.

    Attributes are intentionally private (prefixed with _) because outside
    code should only interact through the public methods below.
    """

    def __init__(self) -> None:
        self._reset()

    # ── Internal setup ─────────────────────────────────────────────────────────

    def _reset(self) -> None:
        """Create a brand-new empty FAISS index and clear all stored data."""
        # IndexFlatIP: brute-force inner product search (exact, not approximate)
        # This is reliable and fast enough for up to ~100k chunks on a laptop.
        self.index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)

        # Parallel lists: chunks[i] has embedding _embeddings[i]
        self._chunks: list[dict] = []
        self._embeddings: list[list[float]] = []

        # Quick lookup for the sidebar document list
        self._doc_names: set[str] = set()

    # ── Adding data ────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: list[dict], embeddings: np.ndarray) -> None:
        """
        Add a batch of text chunks and their pre-computed embeddings.

        Args:
            chunks:     list of dicts with keys: text, page_num, doc_name
            embeddings: float32 numpy array, shape (len(chunks), EMBEDDING_DIMENSION)
        """
        if not chunks:
            return

        arr = np.array(embeddings, dtype=np.float32)
        self.index.add(arr)                         # add to FAISS index

        self._chunks.extend(chunks)
        self._embeddings.extend(arr.tolist())       # store as plain Python lists

        for chunk in chunks:
            self._doc_names.add(chunk["doc_name"])

    # ── Searching ─────────────────────────────────────────────────────────────

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = TOP_K,
        threshold: float = SIMILARITY_THRESHOLD,
        doc_filter: set[str] | None = None,
    ) -> list[dict]:
        """
        Find the top-k most similar chunks for a given query vector.

        Args:
            query_vector: 1-D float32 array of shape (EMBEDDING_DIMENSION,)
            top_k:        maximum number of results to return
            threshold:    minimum similarity score; chunks below this are dropped
            doc_filter:   if provided, only return chunks from these document names

        Returns:
            List of chunk dicts ordered by similarity (highest first).
            Each dict has an extra 'score' key with the similarity value.
        """
        if self.is_empty:
            return []

        # Search more candidates when filtering by document so we still get
        # top_k results even if many candidates are from excluded documents.
        candidate_k = min(
            self.index.ntotal,
            top_k * 4 if doc_filter else top_k,
        )

        q = np.array([query_vector], dtype=np.float32)
        scores, indices = self.index.search(q, candidate_k)

        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:               # FAISS returns -1 for empty slots
                continue
            if float(score) < threshold:
                continue                # below similarity threshold, skip

            chunk = dict(self._chunks[idx])     # copy to avoid mutating stored data
            chunk["score"] = float(score)

            if doc_filter and chunk["doc_name"] not in doc_filter:
                continue               # document not selected by user

            results.append(chunk)
            if len(results) >= top_k:
                break                  # collected enough results

        return results

    # ── Removing a document ───────────────────────────────────────────────────

    def remove_document(self, doc_name: str) -> None:
        """
        Remove all chunks belonging to *doc_name* and rebuild the FAISS index.

        Since FAISS does not support in-place deletion we:
          1. Filter out this document's chunks and embeddings.
          2. Call _reset() to clear the index.
          3. Re-add the remaining data.

        Args:
            doc_name: exact document name to remove (must match chunk['doc_name'])
        """
        if doc_name not in self._doc_names:
            return              # document not in store; nothing to do

        # Partition into kept and removed
        kept_chunks: list[dict] = []
        kept_embeddings: list[list[float]] = []
        for chunk, emb in zip(self._chunks, self._embeddings):
            if chunk["doc_name"] != doc_name:
                kept_chunks.append(chunk)
                kept_embeddings.append(emb)

        # Rebuild from scratch
        self._reset()
        if kept_chunks:
            arr = np.array(kept_embeddings, dtype=np.float32)
            self.index.add(arr)
            self._chunks = kept_chunks
            self._embeddings = kept_embeddings
            for c in kept_chunks:
                self._doc_names.add(c["doc_name"])

    # ── Properties ────────────────────────────────────────────────────────────

    def get_document_list(self) -> list[str]:
        """Return a sorted list of all indexed document names."""
        return sorted(self._doc_names)

    @property
    def total_chunks(self) -> int:
        """Total number of text chunks currently indexed."""
        return len(self._chunks)

    @property
    def is_empty(self) -> bool:
        """True if the index contains no vectors yet."""
        return self.index.ntotal == 0
