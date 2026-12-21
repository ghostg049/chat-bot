"""
app.py
-------
Main Streamlit application — the web interface for the RAG Chatbot.

HOW TO RUN:
    streamlit run app.py

LAYOUT:
    Left sidebar  → Document upload, document list, RAG settings
    Main area     → Chat interface (messages, citations, clear button)

HOW STREAMLIT WORKS (quick primer for beginners):
    • Every time the user interacts with the page, Streamlit re-runs this
      entire file from top to bottom.
    • st.session_state is a dictionary that PERSISTS between re-runs.
      We use it to store the vector store, chat history, and processed docs.
    • st.cache_resource caches objects (like the ML model) across re-runs
      so we don't reload a 90 MB model on every button click.
"""

import streamlit as st
import time

# ── Page configuration (must be the FIRST Streamlit call) ─────────────────────
st.set_page_config(
    page_title="RAG Chatbot — Document Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "Intelligent Document-Based RAG Chatbot — College Project",
    },
)

# ── Project imports ────────────────────────────────────────────────────────────
from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    SIMILARITY_THRESHOLD,
    GEMINI_API_KEY,
    MAX_HISTORY_TURNS,
)
from services.document_processor import process_uploaded_files
from services.embeddings import embed_texts, get_embedding_model
from services.vector_store import VectorStore
from services.retriever import retrieve
from services.chatbot import generate_answer
from utils.citations import format_citations, format_citation_badge
from utils.helpers import truncate_history

# ── Cache the embedding model so it loads once per session ────────────────────
@st.cache_resource(show_spinner="Loading embedding model (first time only)…")
def load_model():
    """Load and cache the Sentence Transformer model."""
    return get_embedding_model()

# Pre-load so the sidebar doesn't lag on first upload
load_model()


# ── Session state initialisation ───────────────────────────────────────────────
# We check each key individually so Streamlit's hot-reload doesn't wipe state.

def _init_state() -> None:
    """Initialise all session state keys on first run."""
    defaults = {
        "vector_store": VectorStore(),
        "chat_history": [],                 # list of {role, content, ?citations}
        "processed_docs": {},               # {filename: {hash, page_count, chunk_count}}
        "processed_hashes": set(),          # SHA-256 hashes of indexed files
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

_init_state()


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.title("📚 Document Manager")
    st.caption("Upload PDFs, configure retrieval settings.")
    st.divider()

    # ── API key warning ────────────────────────────────────────────────────────
    if not GEMINI_API_KEY:
        st.error(
            "⚠️ **GEMINI_API_KEY not set.**\n\n"
            "Copy `.env.example` → `.env` and add your key.\n\n"
            "[Get a free key →](https://aistudio.google.com/app/apikey)"
        )

    # ── File uploader ──────────────────────────────────────────────────────────
    st.subheader("📂 Upload Documents")

    # Chunking settings BEFORE upload so user can tune before processing
    with st.expander("⚙️ Chunking Settings", expanded=False):
        chunk_size = st.slider(
            "Chunk Size (characters)",
            min_value=200,
            max_value=2000,
            value=CHUNK_SIZE,
            step=100,
            help="Larger chunks = more context per result; smaller = more precise.",
        )
        chunk_overlap = st.slider(
            "Chunk Overlap (characters)",
            min_value=0,
            max_value=500,
            value=CHUNK_OVERLAP,
            step=25,
            help="Overlap prevents losing meaning at chunk boundaries.",
        )

    uploaded_files = st.file_uploader(
        "Drop PDF files here or click Browse",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    process_btn = st.button(
        "🔄  Process Documents",
        type="primary",
        disabled=(not uploaded_files),
        use_container_width=True,
        help="Embed and index the uploaded PDFs.",
    )

    if  process_btn and uploaded_files:
        processing_start = time.perf_counter()
        embedding_time = 0.0

        progress = st.progress(0, text="Starting…")
        total = len(uploaded_files)

        with st.spinner("Processing documents…"):
            results = process_uploaded_files(
                uploaded_files,
                st.session_state.processed_hashes,
                chunk_size,
                chunk_overlap,
            )

        for i, result in enumerate(results):
            progress.progress((i + 1) / total, text=f"Indexing {result['filename']}…")

            if result["status"] == "success":
               chunks = result["chunks"]
               texts = [c["text"] for c in chunks]

               with st.spinner(f"Embedding {result['filename']}…"):
                embed_start = time.perf_counter()
                embeddings = embed_texts(texts)
                embedding_time += time.perf_counter() - embed_start

    

                st.session_state.vector_store.add_chunks(chunks, embeddings)
                st.session_state.processed_hashes.add(result["hash"])
                st.session_state.processed_docs[result["filename"]] = {
                    "hash": result["hash"],
                    "page_count": result["page_count"],
                    "chunk_count": len(chunks),
                }
                st.success(result["message"])

            elif result["status"] == "duplicate":
                st.warning(result["message"])

            else:  # "empty" or "error"
                st.error(result["message"])

        progress.empty()
        total_processing_time = time.perf_counter() - processing_start

        st.write("### ⏱️ Processing Performance")
        st.write(f"Total processing: {total_processing_time:.2f} seconds")
        st.write(f"Embedding generation: {embedding_time:.2f} seconds")

    # ── Indexed documents list ─────────────────────────────────────────────────
    if st.session_state.processed_docs:
        st.divider()
        st.subheader("📁 Indexed Documents")
        st.caption(
            f"Total chunks in index: **{st.session_state.vector_store.total_chunks:,}**"
        )

        for doc_name, info in list(st.session_state.processed_docs.items()):
            col_info, col_btn = st.columns([4, 1])
            with col_info:
                st.markdown(
                    f"**{doc_name}**  \n"
                    f"<small>{info['page_count']} pages · {info['chunk_count']} chunks</small>",
                    unsafe_allow_html=True,
                )
            with col_btn:
                if st.button("🗑️", key=f"del_{doc_name}", help=f"Remove {doc_name}"):
                    with st.spinner(f"Removing {doc_name}…"):
                        st.session_state.vector_store.remove_document(doc_name)
                    del st.session_state.processed_docs[doc_name]
                    st.rerun()

    # ── RAG Retrieval Settings ─────────────────────────────────────────────────
    st.divider()
    st.subheader("⚙️ Retrieval Settings")

    top_k = st.slider(
        "Chunks to Retrieve (Top-K)",
        min_value=1,
        max_value=10,
        value=TOP_K,
        help="How many document passages are retrieved per question.",
    )
    threshold = st.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=SIMILARITY_THRESHOLD,
        step=0.05,
        format="%.2f",
        help="Minimum relevance score (0 = include everything, 1 = exact match only).",
    )

    # ── Document search filter ─────────────────────────────────────────────────
    doc_filter: set[str] | None = None
    if st.session_state.processed_docs:
        st.divider()
        st.subheader("🔍 Search Filter")
        all_docs = list(st.session_state.processed_docs.keys())
        selected = st.multiselect(
            "Search only in:",
            options=all_docs,
            default=all_docs,
            help="Deselect documents to exclude them from retrieval.",
        )
        doc_filter = set(selected) if selected else None


# ══════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════════════════

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("🤖 Intelligent RAG Chatbot")
st.markdown(
    "Ask questions in plain English. The chatbot retrieves relevant passages "
    "from your uploaded documents and generates answers with **source citations**."
)

# ── API key guard ──────────────────────────────────────────────────────────────
if not GEMINI_API_KEY:
    st.warning(
        "**Setup required:** Add your Gemini API key to the `.env` file to start chatting.\n\n"
        "See the sidebar for instructions."
    )
    st.stop()

# ── Top action bar ─────────────────────────────────────────────────────────────
col_spacer, col_clear = st.columns([5, 1])
with col_clear:
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

st.divider()

# ── Chat message history ───────────────────────────────────────────────────────
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show source citations for assistant messages
        if msg["role"] == "assistant" and msg.get("citations"):
            cites = msg["citations"]
            with st.expander(f"📚 Sources ({len(cites)} reference{'s' if len(cites) > 1 else ''})"):
                for cite in cites:
                    st.markdown(format_citation_badge(cite))
                    st.markdown(
                        f"<blockquote style='color:#555;font-size:0.85em'>{cite['snippet']}</blockquote>",
                        unsafe_allow_html=True,
                    )
                    st.markdown("---")

        # Show rewritten query (only stored for the most recent answer)
        if msg.get("rewritten_query") and msg["rewritten_query"] != msg.get("original_question"):
            st.caption(f"🔍 Search query rewritten to: *{msg['rewritten_query']}*")

# ── Empty state prompt ─────────────────────────────────────────────────────────
if st.session_state.vector_store.is_empty:
    st.info(
        "👆 **Upload PDFs** using the sidebar, then click **Process Documents** to start chatting.",
        icon="ℹ️",
    )
    st.stop()

# ── Chat input ─────────────────────────────────────────────────────────────────
user_question = st.chat_input(
    "Ask a question about your documents…",
    max_chars=1000,
)

if user_question:
    # ── Display user message ───────────────────────────────────────────────────
    with st.chat_message("user"):
        st.markdown(user_question)

    # Add to history immediately (so it shows while we generate)
    st.session_state.chat_history.append(
        {"role": "user", "content": user_question}
    )

    # ── Generate response ──────────────────────────────────────────────────────
    with st.chat_message("assistant"):

        with st.status("Searching documents…", expanded=False) as status_box:
            # History excludes the just-added user message (we pass prior turns)
            prior_history = st.session_state.chat_history[:-1]

            # Retrieve relevant chunks
            retrieval_start = time.perf_counter()

            chunks, standalone_query = retrieve(
                question=user_question,
                history=prior_history,
                vector_store=st.session_state.vector_store,
                top_k=top_k,
                threshold=threshold,
                doc_filter=doc_filter,
            )
            retrieval_time = time.perf_counter() - retrieval_start

            if standalone_query != user_question:
                status_box.write(f"Query rewritten → *{standalone_query}*")

            status_box.write(f"Retrieved {len(chunks)} relevant chunk(s).")

            # Generate answer
            status_box.update(label="Generating answer…")
            generation_start = time.perf_counter()

            answer = generate_answer(user_question, chunks, prior_history)

            generation_time = time.perf_counter() - generation_start

            # Format citations
            citations = format_citations(chunks)
            status_box.update(label="Done!", state="complete")

        # ── Display answer ─────────────────────────────────────────────────────
        st.markdown(answer)
        total_query_time = retrieval_time + generation_time

        st.divider()
        st.caption("⏱️ Performance Metrics")

        col1, col2, col3 = st.columns(3)

        with col1:
             st.metric("Retrieval", f"{retrieval_time:.2f}s")

        with col2:
            st.metric("Gemini", f"{generation_time:.2f}s")

        with col3:
             st.metric("Total", f"{total_query_time:.2f}s")

        # ── Display citations ──────────────────────────────────────────────────
        if citations:
            with st.expander(
                f"📚 Sources ({len(citations)} reference{'s' if len(citations) > 1 else ''})",
                expanded=True,
            ):
                for cite in citations:
                    st.markdown(format_citation_badge(cite))
                    st.markdown(
                        f"<blockquote style='color:#555;font-size:0.85em'>{cite['snippet']}</blockquote>",
                        unsafe_allow_html=True,
                    )
                    st.markdown("---")
        else:
            st.caption("ℹ️ No document sources cited — answer based on general knowledge or no relevant chunks found.")

        # Show rewrite hint if query was changed
        if standalone_query != user_question:
            st.caption(f"🔍 Search query rewritten to: *{standalone_query}*")

    # ── Persist assistant message to history ───────────────────────────────────
    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": answer,
            "citations": citations,
            "rewritten_query": standalone_query,
            "original_question": user_question,
        }
    )

    # Trim history so we never send too many tokens to Gemini
    st.session_state.chat_history = truncate_history(
        st.session_state.chat_history,
        max_turns=MAX_HISTORY_TURNS,
    )
