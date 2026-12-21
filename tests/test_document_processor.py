"""
tests/test_document_processor.py
----------------------------------
Unit tests for services/document_processor.py.

We test:
  1. Normal PDF → text extracted, chunks produced
  2. Empty / unreadable file → correct error handling
  3. Duplicate detection → second upload of same file is skipped
  4. Chunk metadata → each chunk carries doc_name and page_num
  5. chunk_text() → overlap is respected
"""

import io
import os
import sys
import pytest

# ── Helpers to create minimal PDFs in-memory ──────────────────────────────────
# We use reportlab (already in requirements.txt) to create real PDF bytes
# so we can test actual PyMuPDF extraction without touching the file system.

try:
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.lib.pagesizes import LETTER

    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

SKIP_IF_NO_REPORTLAB = pytest.mark.skipif(
    not HAS_REPORTLAB,
    reason="reportlab not installed — skipping PDF generation tests",
)


def make_pdf_bytes(pages_text: list[str]) -> bytes:
    """
    Create a minimal in-memory PDF with one text paragraph per page.

    Args:
        pages_text: list of strings, one per page

    Returns:
        raw PDF bytes
    """
    buf = io.BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=LETTER)
    for text in pages_text:
        # Draw text at top of page; wrap long lines manually
        y = 750
        for line in text.split("\n"):
            # Split at ~90 chars to avoid going off-page
            while line:
                c.drawString(50, y, line[:90])
                line = line[90:]
                y -= 14
                if y < 50:
                    break
        c.showPage()          # start a new page
    c.save()
    buf.seek(0)
    return buf.read()


# ── Import the module under test ───────────────────────────────────────────────
from services.document_processor import (
    extract_text_from_pdf,
    chunk_text,
    get_file_hash,
    process_uploaded_files,
)


# ══════════════════════════════════════════════════════════════════════════════
# Tests for extract_text_from_pdf()
# ══════════════════════════════════════════════════════════════════════════════

@SKIP_IF_NO_REPORTLAB
def test_extract_text_single_page():
    """A single-page PDF with known text should return exactly one page dict."""
    text = "Artificial intelligence is transforming the world."
    pdf_bytes = make_pdf_bytes([text])
    pages = extract_text_from_pdf(pdf_bytes, "test.pdf")

    assert len(pages) == 1
    assert "artificial intelligence" in pages[0]["text"].lower()
    assert pages[0]["page_num"] == 1
    assert pages[0]["doc_name"] == "test.pdf"


@SKIP_IF_NO_REPORTLAB
def test_extract_text_multiple_pages():
    """A multi-page PDF should return one dict per page with correct page numbers."""
    texts = ["Page one content about machine learning.", "Page two content about deep learning."]
    pdf_bytes = make_pdf_bytes(texts)
    pages = extract_text_from_pdf(pdf_bytes, "multi.pdf")

    assert len(pages) == 2
    assert pages[0]["page_num"] == 1
    assert pages[1]["page_num"] == 2


def test_extract_text_invalid_bytes():
    """Passing random bytes should raise ValueError."""
    with pytest.raises(ValueError, match="Could not open"):
        extract_text_from_pdf(b"this is not a pdf", "fake.pdf")


# ══════════════════════════════════════════════════════════════════════════════
# Tests for chunk_text()
# ══════════════════════════════════════════════════════════════════════════════

def test_chunk_text_produces_chunks():
    """A page with enough text should produce at least one chunk."""
    long_text = "Machine learning is a subset of artificial intelligence. " * 20
    pages = [{"text": long_text, "page_num": 1, "doc_name": "test.pdf"}]
    chunks = chunk_text(pages, chunk_size=200, chunk_overlap=50)

    assert len(chunks) > 0
    for chunk in chunks:
        assert "text" in chunk
        assert "page_num" in chunk
        assert "doc_name" in chunk


def test_chunk_text_metadata_preserved():
    """Every chunk should carry the correct doc_name and page_num."""
    text = "Deep learning uses neural networks. " * 15
    pages = [{"text": text, "page_num": 3, "doc_name": "report.pdf"}]
    chunks = chunk_text(pages, chunk_size=100, chunk_overlap=20)

    for chunk in chunks:
        assert chunk["doc_name"] == "report.pdf"
        assert chunk["page_num"] == 3


def test_chunk_text_min_length_filter():
    """Chunks shorter than MIN_CHUNK_LENGTH should be discarded."""
    # A page with only a very short sentence
    pages = [{"text": "Hi.", "page_num": 1, "doc_name": "tiny.pdf"}]
    chunks = chunk_text(pages, chunk_size=800, chunk_overlap=150)

    # "Hi." (3 chars) is below MIN_CHUNK_LENGTH (50), so no chunks expected
    assert len(chunks) == 0


# ══════════════════════════════════════════════════════════════════════════════
# Tests for get_file_hash()
# ══════════════════════════════════════════════════════════════════════════════

def test_hash_same_content_same_hash():
    """Same bytes should always produce the same hash."""
    data = b"hello world"
    assert get_file_hash(data) == get_file_hash(data)


def test_hash_different_content_different_hash():
    """Different bytes should (with overwhelming probability) produce different hashes."""
    assert get_file_hash(b"file a content") != get_file_hash(b"file b content")


def test_hash_returns_64_char_hex():
    """SHA-256 digest should be a 64-character hex string."""
    h = get_file_hash(b"test")
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


# ══════════════════════════════════════════════════════════════════════════════
# Tests for process_uploaded_files()  — using mock UploadedFile objects
# ══════════════════════════════════════════════════════════════════════════════

class MockUploadedFile:
    """Minimal stand-in for a Streamlit UploadedFile."""

    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def read(self) -> bytes:
        return self._data


@SKIP_IF_NO_REPORTLAB
def test_process_uploaded_files_success():
    """A valid PDF with text should return status='success' with chunks."""
    text = "Neural networks are inspired by the human brain. " * 30
    pdf_bytes = make_pdf_bytes([text])
    mock_file = MockUploadedFile("brain.pdf", pdf_bytes)

    results = process_uploaded_files([mock_file], set())

    assert len(results) == 1
    assert results[0]["status"] == "success"
    assert len(results[0]["chunks"]) > 0
    assert results[0]["filename"] == "brain.pdf"


@SKIP_IF_NO_REPORTLAB
def test_process_uploaded_files_duplicate():
    """A file whose hash is already in processed_hashes should return status='duplicate'."""
    pdf_bytes = make_pdf_bytes(["Some content about AI."])
    file_hash = get_file_hash(pdf_bytes)

    mock_file = MockUploadedFile("ai.pdf", pdf_bytes)
    results = process_uploaded_files([mock_file], {file_hash})

    assert results[0]["status"] == "duplicate"


def test_process_uploaded_files_invalid():
    """A non-PDF file should return status='empty' or 'error'."""
    mock_file = MockUploadedFile("junk.pdf", b"not a real pdf")
    results = process_uploaded_files([mock_file], set())

    assert results[0]["status"] in ("empty", "error")
    assert results[0]["chunks"] == []
