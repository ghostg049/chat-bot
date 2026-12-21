"""
services/retriever.py
----------------------
Step 4 of the RAG pipeline: find the most relevant chunks for a user question.

TWO JOBS IN THIS MODULE:

1. QUERY REWRITING
   When a user asks "What about its disadvantages?" the word "its" is ambiguous
   without context.  We send the last few conversation turns to Gemini and ask
   it to rewrite the follow-up as a self-contained question:
     "What about its disadvantages?" → "What are the disadvantages of neural networks?"
   This makes the FAISS search far more accurate for follow-up questions.

2. RETRIEVAL
   We embed the (possibly rewritten) query and search the FAISS index for the
   most similar chunks.  An optional document filter lets the user restrict the
   search to specific uploaded files.
"""

from google import genai

from config import GEMINI_API_KEY, GEMINI_MODEL, TOP_K, SIMILARITY_THRESHOLD
from services.embeddings import embed_query
from services.vector_store import VectorStore


# ── Query rewriting ────────────────────────────────────────────────────────────

def rewrite_query(question: str, history: list[dict]) -> str:
    """
    Rewrite a follow-up question into a standalone question using Gemini.

    If there is no conversation history, or if Gemini fails, we return the
    original question unchanged — so retrieval always has something to work with.

    Args:
        question: the user's raw question (may contain pronouns / references)
        history:  list of {role, content} dicts from the current session

    Returns:
        A standalone question string suitable for embedding and retrieval.
    """
    # First message — no history, nothing to rewrite
    if not history:
        return question

    # Only use the last 3 turns to keep the prompt small
    recent = history[-6:]          # 6 messages = 3 user-assistant pairs
    history_text = "\n".join(
        f"{'User' if h['role'] == 'user' else 'Assistant'}: {h['content'][:400]}"
        for h in recent
    )

    prompt = (
        "Given the conversation history below and a follow-up question, "
        "rewrite the follow-up question as a complete standalone question "
        "that can be understood without the history.\n\n"
        f"Conversation History:\n{history_text}\n\n"
        f"Follow-up Question: {question}\n\n"
        "Standalone Question (output ONLY the rewritten question, no extra text):"
    )

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        rewritten = response.text.strip()
        # Sanity check: if Gemini returned something reasonable, use it
        if rewritten and len(rewritten) > 5:
            return rewritten
    except Exception:
        pass    # Fall through to returning the original question

    return question


# ── Full retrieval pipeline ────────────────────────────────────────────────────

def retrieve(
    question: str,
    history: list[dict],
    vector_store: VectorStore,
    top_k: int = TOP_K,
    threshold: float = SIMILARITY_THRESHOLD,
    doc_filter: set[str] | None = None,
) -> tuple[list[dict], str]:
    """
    Full retrieval pipeline: rewrite → embed → search.

    Args:
        question:     the user's current question
        history:      conversation history (all messages before this question)
        vector_store: the populated VectorStore instance
        top_k:        maximum chunks to return
        threshold:    minimum similarity score
        doc_filter:   set of document names to restrict search to (None = all)

    Returns:
        A tuple of:
            chunks          : list of retrieved chunk dicts (with 'score' added)
            standalone_query: the (possibly rewritten) query that was embedded
    """
    if vector_store.is_empty:
        return [], question

    # ── Step 1: Rewrite the question if it's a follow-up ─────────────────────
    standalone_query = rewrite_query(question, history)

    # ── Step 2: Embed the (rewritten) question ────────────────────────────────
    query_vector = embed_query(standalone_query)

    # ── Step 3: Search FAISS ──────────────────────────────────────────────────
    chunks = vector_store.search(
        query_vector,
        top_k=top_k,
        threshold=threshold,
        doc_filter=doc_filter,
    )

    return chunks, standalone_query
