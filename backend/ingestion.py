"""Pipeline steps 1-3: loading, parsing & preprocessing, chunking & metadata."""
import os
import re
from collections import Counter

import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

CORPUS_DIR = os.getenv(
    "CORPUS_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "corpus"),
)

# Chunking parameters (unit: characters)
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# Chunks shorter than this (signature blocks, page footers) carry almost no
# content but embed close to every question, crowding out real clauses.
MIN_CHUNK_LENGTH = 200


# ─────────────────────────────────────────────────────────────
# Step 1 — Loading
# ─────────────────────────────────────────────────────────────
def load_documents(folder: str) -> list[str]:
    """Step 1: list the PDF files of the corpus folder, sorted by name."""
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if name.lower().endswith(".pdf")
    )


# ─────────────────────────────────────────────────────────────
# Step 2 — Parsing & preprocessing
# ─────────────────────────────────────────────────────────────
def extract_text_from_pdf(pdf_path: str, source: str | None = None) -> list[dict]:
    """Step 2a: extract the raw text of every page with PyMuPDF."""
    source = source or os.path.basename(pdf_path)
    with fitz.open(pdf_path) as doc:
        return [
            {"source": source, "page_number": i + 1, "text": page.get_text()}
            for i, page in enumerate(doc)
        ]


def find_repeated_lines(pages: list[dict], min_ratio: float = 0.5) -> set[str]:
    """Lines that appear on at least half of the pages (running headers,
    footers, page labels). Only meaningful for documents of 3+ pages."""
    if len(pages) < 3:
        return set()
    counts = Counter()
    for page in pages:
        counts.update({line.strip() for line in page["text"].splitlines() if line.strip()})
    return {line for line, n in counts.items() if n / len(pages) >= min_ratio}


def clean_text(text: str, repeated_lines: set[str] = frozenset()) -> str:
    """Step 2b: fix the extraction defects seen in the corpus."""
    # Remove running headers/footers
    lines = [line for line in text.splitlines() if line.strip() not in repeated_lines]
    # Remove a bare page number ("3", "Page 3 of 12") only when it is the first or
    # last non-empty line of the page: a number alone in the body is real content.
    filled = [i for i, line in enumerate(lines) if line.strip()]
    for i in {filled[0], filled[-1]} if filled else ():
        if re.fullmatch(r"\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*", lines[i], re.IGNORECASE):
            lines[i] = ""
    text = "\n".join(lines)
    # Table-of-contents entries: a title, a dot leader, then a page number at line end
    text = re.sub(r"(?m)^[^\n]*\.{5,}[ \t]*\d+[ \t]*$", "", text)
    text = text.replace(" ", " ").replace("­", "")          # nbsp, soft hyphen
    text = re.sub(r"[•●▪]", "-", text)           # bullet glyphs
    # Line break after a hyphen: keep the hyphen, drop the break. Most cases in the
    # corpus are compound words (short-term, case-by-case), not split words.
    text = re.sub(r"(\w)-\n(\w)", r"\1-\2", text)
    text = re.sub(r"[ \t]+", " ", text)                                # repeated spaces
    text = re.sub(r" *\n *", "\n", text)                               # spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)                             # runs of blank lines
    return text.strip()


def preprocess_pages(pages: list[dict]) -> list[dict]:
    """Step 2c: clean every page and drop the pages left empty."""
    repeated = find_repeated_lines(pages)
    cleaned = []
    for page in pages:
        text = clean_text(page["text"], repeated)
        if text:
            cleaned.append({**page, "text": text})
    return cleaned


# ─────────────────────────────────────────────────────────────
# Step 3 — Chunking & metadata
# ─────────────────────────────────────────────────────────────
def split_into_chunks(pages: list[dict]) -> list[dict]:
    """Step 3: split each page into chunks that keep their source document,
    page number and a unique id."""
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = []
    for page in pages:
        page_chunks = [
            c for c in splitter.split_text(page["text"])
            if len(c.strip()) >= MIN_CHUNK_LENGTH
        ]
        for i, chunk in enumerate(page_chunks):
            chunks.append({
                "chunk_id": f"{page['source']}::p{page['page_number']}::c{i + 1}",
                "source": page["source"],
                "page_number": page["page_number"],
                "chunk_number": i + 1,
                "text": chunk,
            })
    return chunks


def process_pdf(pdf_path: str, source: str | None = None) -> list[dict]:
    """Steps 2 and 3 for one file: extract, clean, chunk."""
    pages = extract_text_from_pdf(pdf_path, source)
    return split_into_chunks(preprocess_pages(pages))
