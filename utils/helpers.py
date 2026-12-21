"""
utils/helpers.py
----------------
Small utility functions used across the project.

These functions do simple, focused jobs — hashing files, cleaning filenames,
and trimming conversation history so it never gets too long.
"""

import hashlib
import re


def hash_file(file_bytes: bytes) -> str:
    """
    Generate a SHA-256 fingerprint of a file's raw bytes.

    WHY: If a user uploads the same PDF twice (maybe with a different name),
    the hash will be identical, so we can detect and skip duplicates without
    re-processing.

    Args:
        file_bytes: raw bytes of the uploaded file

    Returns:
        64-character hex string (the SHA-256 digest)
    """
    return hashlib.sha256(file_bytes).hexdigest()


def sanitize_filename(filename: str) -> str:
    """
    Remove characters that could cause file-system or display problems.

    Args:
        filename: original file name string

    Returns:
        cleaned string with special characters replaced by underscores
    """
    return re.sub(r"[^\w\-_\. ]", "_", filename)


def truncate_history(history: list[dict], max_turns: int = 5) -> list[dict]:
    """
    Keep only the most recent *max_turns* conversation turns.

    A single "turn" = one user message + one assistant message.
    We discard the oldest pairs first so the most recent context is always kept.

    Args:
        history:   list of message dicts, each with 'role' and 'content' keys
        max_turns: maximum number of user/assistant pairs to keep

    Returns:
        trimmed history list
    """
    max_messages = max_turns * 2          # 2 messages per turn (user + assistant)
    if len(history) > max_messages:
        return history[-max_messages:]   # keep the tail (most recent)
    return history


def estimate_tokens(text: str) -> int:
    """
    Rough estimate of how many LLM tokens a string uses.

    Rule of thumb: 1 token ≈ 4 characters for English text.
    Useful for checking if a prompt is likely to exceed model context limits.

    Args:
        text: any string

    Returns:
        approximate token count (integer)
    """
    return max(1, len(text) // 4)
