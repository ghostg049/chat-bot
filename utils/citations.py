"""
utils/citations.py
------------------
Functions for formatting source citations that appear below every answer.

Clear citations let users verify that the chatbot's answer actually came from
their documents — this is one of the most important features of a RAG system.
"""


def format_citations(chunks: list[dict]) -> list[dict]:
    """
    Convert raw retrieved chunks into clean citation objects.

    We deduplicate by (document name, page number) so the same page is not
    listed multiple times even if two chunks came from the same page.

    Args:
        chunks: list of chunk dicts with keys: text, doc_name, page_num, score

    Returns:
        list of citation dicts, each with:
            - doc_name  : name of the source PDF
            - page_num  : page where the text was found
            - score     : cosine similarity score (0.0 – 1.0)
            - snippet   : first 300 characters of the chunk text
    """
    if not chunks:
        return []

    citations: list[dict] = []
    seen: set[tuple] = set()

    for chunk in chunks:
        key = (chunk["doc_name"], chunk["page_num"])
        if key in seen:
            continue                    # skip duplicate (same doc + page)
        seen.add(key)

        # Truncate long chunks to a readable preview
        text = chunk.get("text", "")
        snippet = text[:300] + ("..." if len(text) > 300 else "")

        citations.append(
            {
                "doc_name": chunk["doc_name"],
                "page_num": chunk["page_num"],
                "score": round(chunk.get("score", 0.0), 3),
                "snippet": snippet,
            }
        )

    return citations


def format_citation_badge(citation: dict) -> str:
    """
    Format a single citation as a readable Markdown string.

    Example output:
        📄 **climate_report.pdf** — Page 7  (Relevance: 0.82)

    Args:
        citation: dict from format_citations()

    Returns:
        Markdown-formatted string
    """
    return (
        f"📄 **{citation['doc_name']}** — Page {citation['page_num']}"
        f"  *(Relevance: {citation['score']:.2f})*"
    )


def citations_to_text(citations: list[dict]) -> str:
    """
    Convert a list of citations to a plain-text summary.

    Useful for embedding citation info into prompts or logs.

    Args:
        citations: list of citation dicts

    Returns:
        multi-line string, one citation per line
    """
    if not citations:
        return "No sources found."

    lines = []
    for i, c in enumerate(citations, 1):
        lines.append(
            f"[{i}] {c['doc_name']}, Page {c['page_num']} "
            f"(score: {c['score']:.2f})"
        )
    return "\n".join(lines)
