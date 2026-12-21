"""
config.py
---------
Central configuration for the RAG Chatbot.

All tuneable parameters live here. Change a value once and it takes effect
everywhere in the application — no hunting through multiple files.
"""

import os
import warnings

# Suppress harmless Hugging Face Windows symlink and download warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")

from dotenv import load_dotenv

# Load environment variables from the .env file in the project root
load_dotenv()


def _get_setting(name: str, default: str = "") -> str:
    """Read a setting from environment variables, falling back to Streamlit secrets."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        secret = st.secrets.get(name)
        if secret:
            return str(secret)
    except Exception:
        pass
    return default


# ── Language Model (Gemini) ────────────────────────────────────────────────────
# Get your free API key at https://aistudio.google.com/app/apikey
GEMINI_API_KEY: str = _get_setting("GEMINI_API_KEY", "")

# gemini-2.5-flash is fast, accurate, and supported by current Gemini API
GEMINI_MODEL: str = _get_setting("GEMINI_MODEL", "gemini-2.5-flash")

# ── Embedding Model ─────────────────────────────────────────────────────────────
# Runs locally on your CPU — no API key required.
# First run downloads ~90 MB; subsequent runs use the cached model.
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION: int = 384   # Number of dimensions in each embedding vector

# ── Text Chunking ───────────────────────────────────────────────────────────────
# CHUNK_SIZE    : approximate number of characters per chunk
# CHUNK_OVERLAP : how many characters the next chunk shares with the previous one
#                 (overlap prevents losing context at chunk boundaries)
# MIN_CHUNK_LENGTH : discard chunks shorter than this (usually headers / noise)
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 150
MIN_CHUNK_LENGTH: int = 50

# ── Retrieval ───────────────────────────────────────────────────────────────────
# TOP_K              : how many chunks to retrieve for each question
# SIMILARITY_THRESHOLD : minimum cosine similarity (0.0–1.0) to include a chunk.
#                        Lower = more results but less relevant;
#                        Higher = fewer results but more precise.
TOP_K: int = 5
SIMILARITY_THRESHOLD: float = 0.30

# ── Conversation Memory ─────────────────────────────────────────────────────────
# How many past conversation turns (user + assistant pairs) to keep in context.
MAX_HISTORY_TURNS: int = 5
