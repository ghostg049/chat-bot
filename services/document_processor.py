"""
services/document_processor.py
--------------------------------
Step 1 of the RAG pipeline: read PDFs, split text into chunks.

WHAT HAPPENS HERE (in plain English):
  1. A user uploads a PDF file.
  2. We open it page-by-page with PyMuPDF and extract the raw text.
  3. We split that text into overlapping "chunks" (short passages).
  4. Every chunk remembers which document and which page it came from.
  5. These chunks are passed to the embedding module next.

WHY CHUNKS?
  Language models have a limited "context window" — they cannot read an
  entire book at once. Splitting into chunks lets us find and send only
  the relevant passages to Gemini, which is both faster and more accurate.
"""

import hashlib
import io

import pymupdf as fitz  # PyMuPDF — pip install PyMuPDF

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:                          # older LangChain versions
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore

from config import CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_LENGTH


# ── Low-level helpers ──────────────────────────────────────────────────────────

def get_file_hash(file_bytes: bytes) -> str:
    """
    Return the SHA-256 fingerprint of a file's raw bytes.

    Used for duplicate detection: if two uploaded files share the same hash
    they are byte-for-byte identical, so we skip re-processing the second one.
    """
    return hashlib.sha256(file_bytes).hexdigest()


def extract_text_from_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    """
    Open a PDF from raw bytes and extract text page-by-page.

    Args:
        file_bytes: raw bytes from the uploaded file
        filename:   display name of the PDF (e.g. "climate_report.pdf")

    Returns:
        List of page dicts, each with:
            - text     : the extracted text for that page
            - page_num : 1-based page number
            - doc_name : filename passed in

    Raises:
        ValueError: if the file cannot be opened or contains no readable text
    """
    try:
        # fitz.open with a BytesIO-wrapped buffer handles bytes safely
        doc = fitz.open(stream=io.BytesIO(file_bytes), filetype="pdf")
    except Exception as exc:
        raise ValueError(
            f"Could not open '{filename}' as a PDF. "
            f"The file may be corrupted or password-protected. ({exc})"
        ) from exc

    pages: list[dict] = []
    for page_index in range(len(doc)):
        page = doc[page_index]
        text = page.get_text()                  # returns "" for image-only pages
        if text.strip():                        # skip blank / scanned pages
            pages.append(
                {
                    "text": text,
                    "page_num": page_index + 1, # 1-based so it matches the PDF reader
                    "doc_name": filename,
                }
            )

    doc.close()

    if not pages:
        raise ValueError(
            f"'{filename}' contains no readable text. "
            "It may be a scanned image PDF without OCR, or it may be empty."
        )

    return pages


def chunk_text(
    pages: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split page text into overlapping chunks using LangChain's splitter.

    RecursiveCharacterTextSplitter tries to split on paragraph breaks (\\n\\n),
    then newlines, then sentences, then words — whichever keeps chunks under
    chunk_size characters without cutting mid-sentence.

    Args:
        pages:         list of page dicts from extract_text_from_pdf()
        chunk_size:    target character count per chunk
        chunk_overlap: character overlap between adjacent chunks

    Returns:
        List of chunk dicts, each with:
            - text     : the chunk text
            - page_num : source page number
            - doc_name : source document name
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: list[dict] = []
    for page in pages:
        splits = splitter.split_text(page["text"])
        for split in splits:
            cleaned = split.strip()
            if len(cleaned) >= MIN_CHUNK_LENGTH:  # discard noise / headers
                chunks.append(
                    {
                        "text": cleaned,
                        "page_num": page["page_num"],
                        "doc_name": page["doc_name"],
                    }
                )

    return chunks


# ── High-level orchestrator ────────────────────────────────────────────────────

def process_uploaded_files(
    uploaded_files,                  # list of Streamlit UploadedFile objects
    processed_hashes: set,           # hashes of already-indexed documents
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    Process a list of uploaded PDF files end-to-end.

    For each file:
      • Compute its SHA-256 hash (duplicate check)
      • Extract text page-by-page
      • Split into chunks
      • Return result dicts that the caller uses to update the vector store

    Args:
        uploaded_files:   list of Streamlit UploadedFile objects
        processed_hashes: set of hashes already in the index (modified in-place
                          by the caller after a successful add)
        chunk_size:       characters per chunk
        chunk_overlap:    overlap between chunks

    Returns:
        List of result dicts, one per file.  Each dict has:
            status   : "success" | "duplicate" | "empty" | "error"
            filename : original file name
            message  : human-readable status message
            chunks   : list of chunk dicts (empty on failure)
            hash     : SHA-256 of the file bytes (present on success/duplicate)
            page_count: number of readable pages (present on success)
    """
    results: list[dict] = []

    for uploaded_file in uploaded_files:
        filename = uploaded_file.name
        file_bytes = uploaded_file.read()   # read once; pointer moves to end

        # ── 1. Duplicate check ────────────────────────────────────────────────
        file_hash = get_file_hash(file_bytes)
        if file_hash in processed_hashes:
            results.append(
                {
                    "status": "duplicate",
                    "filename": filename,
                    "message": (
                        f"⚠️ '{filename}' has already been processed. "
                        "Skipping to avoid duplicates."
                    ),
                    "chunks": [],
                    "hash": file_hash,
                }
            )
            continue

        # ── 2. Extract text ───────────────────────────────────────────────────
        try:
            pages = extract_text_from_pdf(file_bytes, filename)
        except ValueError as exc:
            results.append(
                {
                    "status": "empty",
                    "filename": filename,
                    "message": str(exc),
                    "chunks": [],
                }
            )
            continue
        except Exception as exc:
            results.append(
                {
                    "status": "error",
                    "filename": filename,
                    "message": f"❌ Unexpected error reading '{filename}': {exc}",
                    "chunks": [],
                }
            )
            continue

        # ── 3. Chunk text ─────────────────────────────────────────────────────
        chunks = chunk_text(pages, chunk_size, chunk_overlap)
        if not chunks:
            results.append(
                {
                    "status": "empty",
                    "filename": filename,
                    "message": (
                        f"'{filename}' was read but produced no usable text chunks. "
                        "The content may be too short or entirely non-textual."
                    ),
                    "chunks": [],
                }
            )
            continue

        # ── 4. Success ────────────────────────────────────────────────────────
        results.append(
            {
                "status": "success",
                "filename": filename,
                "message": (
                    f"✅ '{filename}' processed: "
                    f"{len(pages)} page(s), {len(chunks)} chunk(s) ready for indexing."
                ),
                "chunks": chunks,
                "hash": file_hash,
                "page_count": len(pages),
            }
        )

    return results
