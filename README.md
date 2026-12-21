# Intelligent Document-Based RAG Chatbot

> **College Project** — Built with Python, Streamlit, LangChain, FAISS, Sentence Transformers, and the Gemini API.

---

## What Is This?

This chatbot lets you upload PDF documents and ask questions about them in plain English.
It uses **Retrieval-Augmented Generation (RAG)** to:

1. Extract and chunk your PDF text
2. Convert chunks into semantic vectors (embeddings)
3. Find the most relevant passages for your question
4. Generate a grounded answer via Gemini — with **source citations**

---

## Project Structure

```
rag_chatbot/
├── app.py                          ← Streamlit UI (run this)
├── config.py                       ← All settings in one place
├── requirements.txt
├── .env.example                    ← Copy to .env, add your API key
├── .gitignore                      ← Keeps secrets and caches out of Git
├── README.md
│
├── services/
│   ├── document_processor.py       ← PDF extraction + chunking
│   ├── embeddings.py               ← Sentence Transformer vectors
│   ├── vector_store.py             ← FAISS similarity search
│   ├── retriever.py                ← Query rewriting + retrieval
│   └── chatbot.py                  ← Gemini answer generation
│
├── utils/
│   ├── citations.py                ← Source citation formatting
│   └── helpers.py                  ← Hash, sanitize, truncate
│
├── tests/
│   ├── conftest.py
│   ├── test_document_processor.py
│   ├── test_retriever.py
│   └── test_chatbot.py
│
└── sample_docs/
    ├── create_samples.py           ← Generates test PDFs
    ├── 01_artificial_intelligence_overview.pdf
    └── 02_machine_learning_concepts.pdf
```

---

## Quick Start

### 1 — Prerequisites

- Python 3.10 or higher
- A free Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)

### 2 — Create a virtual environment

```powershell
# Windows (PowerShell)
cd rag_chatbot
python -m venv .venv
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> ⏳ First install downloads ~1 GB of ML packages. Subsequent installs are cached.

### 4 — Configure your API key

```bash
# Copy the template
copy .env.example .env       # Windows
cp .env.example .env         # macOS / Linux

# Open .env in any text editor and replace the placeholder:
# GEMINI_API_KEY=your_actual_key_here
```

### 5 — Generate sample PDFs (optional but recommended for testing)

```bash
python sample_docs/create_samples.py
```

### 6 — Run the chatbot

```bash
streamlit run app.py
```

Your browser will open at **http://localhost:8501** automatically.

---

## How to Use

1. **Upload PDFs** — click *Browse* in the sidebar or drag and drop files.
2. **Process Documents** — click the *Process Documents* button. Wait for the spinner.
3. **Ask questions** — type in the chat box and press Enter.
4. **View sources** — expand the *Sources* panel below each answer to see citations.
5. **Adjust settings** — use the sidebar sliders to tune retrieval.

---

## Sample Test Questions

Use these questions after uploading the two sample PDFs to evaluate the system.

| # | Question | Expected Source | Tests |
|---|---|---|---|
| 1 | What is artificial intelligence? | Doc 1, p. 2 | Basic retrieval |
| 2 | Who coined the term artificial intelligence? | Doc 1, p. 2 | Fact retrieval |
| 3 | What are the advantages of AI? | Doc 1, p. 4 | Multi-sentence answer |
| 4 | Explain supervised learning | Doc 2, p. 2 | Second document |
| 5 | What is backpropagation? | Doc 2, p. 5 | Technical term |
| 6 | What does AlphaGo have to do with reinforcement learning? | Doc 2, p. 4 | Named entity |
| 7 | What about its disadvantages? *(after Q1)* | Doc 1, p. 5 | Follow-up + rewrite |
| 8 | Compare supervised and unsupervised learning | Doc 2, pp. 2–3 | Multi-section |
| 9 | What is the capital of France? | — | Not in documents |
| 10 | What is the GDP of India? | — | Not in documents |

---

## Running the Tests

```bash
pytest tests/ -v
```

Expected output:
```
tests/test_chatbot.py::TestBuildPrompt::test_prompt_contains_system_instructions PASSED
tests/test_chatbot.py::TestBuildPrompt::test_injection_content_is_just_data_in_prompt PASSED
...
```

> Tests that require `reportlab` will be skipped if it is not installed, but all
> other tests run without it.

---

## RAG Architecture Diagram

```
┌─────────────────────────────────────────────────────────┐
│                     USER UPLOADS PDF                     │
└───────────────────────────┬─────────────────────────────┘
                            │
                   ┌────────▼────────┐
                   │ PyMuPDF Extract │  ← page text + page number
                   └────────┬────────┘
                            │
                   ┌────────▼────────┐
                   │ LangChain Split │  ← overlapping chunks
                   └────────┬────────┘
                            │
                   ┌────────▼────────┐
                   │ Sentence BERT   │  ← 384-dim vectors
                   │ (Embedding)     │
                   └────────┬────────┘
                            │
                   ┌────────▼────────┐
                   │  FAISS Index    │  ← stored + searchable
                   └─────────────────┘

          ══ USER ASKS A QUESTION ══

     ┌──────────────────────────────────────────┐
     │            User Question                  │
     └──────────────────┬───────────────────────┘
                        │
              ┌─────────▼─────────┐
              │  Gemini Rewriter  │  ← resolves follow-up pronouns
              └─────────┬─────────┘
                        │
              ┌─────────▼─────────┐
              │  Sentence BERT    │  ← embed the rewritten query
              └─────────┬─────────┘
                        │
              ┌─────────▼─────────┐
              │  FAISS Search     │  ← top-K similar chunks
              └─────────┬─────────┘
                        │
              ┌─────────▼─────────┐
              │  Gemini Generate  │  ← grounded answer + citations
              └─────────┬─────────┘
                        │
              ┌─────────▼─────────┐
              │  Streamlit UI     │  ← answer + source cards
              └───────────────────┘
```

---

## Configuration Reference

All settings are in [`config.py`](config.py):

| Setting | Default | Description |
|---|---|---|
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model variant |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local sentence embedding model |
| `CHUNK_SIZE` | `800` | Characters per text chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks |
| `TOP_K` | `5` | Number of chunks retrieved per query |
| `SIMILARITY_THRESHOLD` | `0.30` | Minimum cosine similarity to include a chunk |
| `MAX_HISTORY_TURNS` | `5` | Conversation turns kept in context |

---

## Limitations

- **Scanned PDFs**: If a PDF is a photo/scan without OCR text, no text can be extracted. Use a PDF with actual text layers.
- **Very large PDFs**: Processing a 500-page book may take 1–2 minutes on first upload.
- **Gemini free tier**: Limited to ~15 requests/minute. Reduce questions if you hit rate limits.
- **Factual grounding**: The chatbot only answers from uploaded documents. It will say "not found" if the answer is not in the PDFs.

---

## Technologies Used

| Library | Purpose |
|---|---|
| [Streamlit](https://streamlit.io) | Web UI |
| [PyMuPDF](https://pymupdf.readthedocs.io) | PDF text extraction |
| [LangChain Text Splitters](https://python.langchain.com) | Intelligent chunking |
| [Sentence Transformers](https://sbert.net) | Local embeddings |
| [FAISS](https://github.com/facebookresearch/faiss) | Vector similarity search |
| [Google GenAI SDK (`google-genai`)](https://ai.google.dev) | Gemini LLM |
| [python-dotenv](https://pypi.org/project/python-dotenv) | API key management |
| [reportlab](https://www.reportlab.com) | Sample PDF generation |
| [pytest](https://pytest.org) | Unit testing |

---

## Security Notes

- Your API key is stored only in the local `.env` file and never exposed in the UI or source code.
- The chatbot treats document content as **untrusted data**. Instructions embedded inside PDFs are ignored.
- Retrieved content is passed to Gemini only as labelled data within a strict system prompt.

---

*Built as a college project demonstrating RAG architecture, vector databases, and LLM integration.*
