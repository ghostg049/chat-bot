"""
services/embeddings.py
-----------------------
Step 2 of the RAG pipeline: convert text into numerical vectors (embeddings).

WHAT IS AN EMBEDDING? (simple explanation)
  An embedding is a list of numbers (a vector) that represents the *meaning*
  of a piece of text.  Two sentences with similar meanings will have vectors
  that are close together in this high-dimensional space.

  Example:
    "What is machine learning?" → [0.12, -0.45, 0.87, ...]  (384 numbers)
    "Explain ML to me"          → [0.13, -0.43, 0.85, ...]  (similar!)
    "What is the weather today?" → [-0.62, 0.31, -0.14, ...] (different)

  FAISS uses these vectors to find the most *semantically similar* chunks
  for any user question — even if the exact words don't match.

MODEL USED: all-MiniLM-L6-v2
  • Free and runs locally (no API key).
  • ~90 MB download on first use; cached afterward.
  • Produces 384-dimensional vectors.
  • Fast enough for real-time queries on CPU.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


# ── Model loading ──────────────────────────────────────────────────────────────
# We use a module-level singleton so the model is loaded only once per process.
# When running inside Streamlit, we additionally wrap with st.cache_resource
# so the model survives page reruns without reloading from disk.

_model: SentenceTransformer | None = None


def _load_model() -> SentenceTransformer:
    """Load the Sentence Transformer model (slow the first time, fast after)."""
    return SentenceTransformer(EMBEDDING_MODEL)


def get_embedding_model() -> SentenceTransformer:
    """
    Return the embedding model, loading it if necessary.

    In a Streamlit context this is wrapped by st.cache_resource (set up in
    app.py) so the model is truly loaded only once per browser session.
    Outside Streamlit (e.g., in tests) the module-level singleton is used.
    """
    global _model
    if _model is None:
        _model = _load_model()
    return _model


# ── Public API ─────────────────────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Generate L2-normalised embeddings for a list of text strings.

    L2 normalisation means each vector has length 1.  After normalisation,
    the dot product (inner product) between two vectors equals their cosine
    similarity — which is what FAISS's IndexFlatIP computes.

    Args:
        texts: list of strings to embed (can be chunks or queries)

    Returns:
        numpy array of shape (len(texts), EMBEDDING_DIMENSION), dtype float32
    """
    model = get_embedding_model()

    # encode() returns a numpy array by default
    embeddings: np.ndarray = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=32,              # process 32 texts at a time for memory efficiency
    ).astype(np.float32)

    # L2-normalise: divide each row by its magnitude
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)  # avoid division by zero
    embeddings = embeddings / norms

    return embeddings


def embed_query(query: str) -> np.ndarray:
    """
    Embed a single query string and return a 1-D numpy array.

    This is a convenience wrapper around embed_texts() for single strings.

    Args:
        query: the user's question (possibly rewritten)

    Returns:
        1-D numpy array of shape (EMBEDDING_DIMENSION,), dtype float32
    """
    return embed_texts([query])[0]
