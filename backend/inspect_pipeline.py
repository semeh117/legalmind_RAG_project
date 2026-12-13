"""Print the intermediate results of every RAG step (for the fiche-réponse).

Usage (from backend/):
    python inspect_pipeline.py                       # steps 1-5
    python inspect_pipeline.py --question "..."      # + steps 6-8
    python inspect_pipeline.py --question "..." --no-llm   # retrieval only
"""
import argparse
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

from embeddings import EMBEDDING_DIM, MODEL_NAME, embed_chunks
from ingestion import (CHUNK_OVERLAP, CHUNK_SIZE, CORPUS_DIR, extract_text_from_pdf,
                       load_documents, preprocess_pages, split_into_chunks)
from retrieval import index_stats, retrieve, store


def title(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", help="question to run through steps 6-8")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--no-llm", action="store_true", help="skip the LLM call")
    parser.add_argument("--preview", type=int, default=600, help="characters of text to show")
    args = parser.parse_args()

    # Step 1 — Loading
    title(f"STEP 1 · LOADING  ({CORPUS_DIR})")
    paths = load_documents(CORPUS_DIR)
    if not paths:
        sys.exit(f"No PDF found in {CORPUS_DIR}")
    all_raw, all_clean = [], []
    for path in paths:
        raw = extract_text_from_pdf(path)
        all_raw.append(raw)
        print(f"  - {os.path.basename(path):55s} {len(raw):3d} pages  "
              f"{os.path.getsize(path) / 1024:7.1f} KB")
    print(f"  Total: {len(paths)} documents, {sum(len(r) for r in all_raw)} pages")

    # Step 2 — Parsing & preprocessing
    title("STEP 2 · PARSING & PREPROCESSING (PyMuPDF + clean_text)")
    for path, raw in zip(paths, all_raw):
        clean = preprocess_pages(raw)
        all_clean.extend(clean)
        n_raw = sum(len(p["text"]) for p in raw)
        n_clean = sum(len(p["text"]) for p in clean)
        print(f"  - {os.path.basename(path):55s} {n_raw:7d} -> {n_clean:7d} chars"
              f"  ({len(raw)} -> {len(clean)} pages)")
    if not all_clean:
        sys.exit("No extractable text in the corpus")
    # Show the same page before and after cleaning: the first page that survived it.
    shown = all_clean[0]
    raw_page = next(p for raw in all_raw for p in raw
                    if p["source"] == shown["source"] and p["page_number"] == shown["page_number"])
    print(f"\n--- RAW text, {shown['source']} p.{shown['page_number']} (first {args.preview} chars) ---")
    print(repr(raw_page["text"][:args.preview]))
    print(f"\n--- CLEANED text, {shown['source']} p.{shown['page_number']} ---")
    print(shown["text"][:args.preview])

    # Step 3 — Chunking & metadata
    title("STEP 3 · CHUNKING & METADATA (RecursiveCharacterTextSplitter)")
    chunks = split_into_chunks(all_clean)
    print(f"  chunk_size={CHUNK_SIZE}  chunk_overlap={CHUNK_OVERLAP}  unit=characters")
    print(f"  Total chunks: {len(chunks)}")
    for c in chunks[:2]:
        meta = {k: v for k, v in c.items() if k != "text"}
        print(f"\n  metadata: {meta}  ({len(c['text'])} chars)")
        print("  text: " + c["text"][:args.preview].replace("\n", "\n        "))

    # Steps 4-5 — Embeddings, indexing & storage
    title(f"STEP 4-5 · EMBEDDINGS ({MODEL_NAME}) + INDEXING (ChromaDB)")
    embedded = embed_chunks(chunks)
    print(f"  Embedding dimension: {len(embedded[0]['embedding'])} (model reports {EMBEDDING_DIM})")
    print(f"  First vector (5 values): {[round(x, 4) for x in embedded[0]['embedding'][:5]]}")
    store(embedded)
    for k, v in index_stats().items():
        print(f"  {k:12s}: {v}")

    if not args.question:
        return

    # Step 6 — Retrieval
    title(f"STEP 6 · RETRIEVAL (cosine, Top-{args.top_k})")
    print(f"  Question: {args.question}\n")
    results = retrieve(args.question, top_k=args.top_k)
    for r in results:
        print(f"  #{r['rank']}  {r['source']}  p.{r['page_number']}  chunk {r['chunk_number']}"
              f"  similarity={r['similarity']:.3f}")
        print("      " + r["text"][:300].replace("\n", " ") + "...\n")

    # Steps 7-8 — Augmentation & generation
    from llm import build_prompt, cited_sources, get_answer
    title("STEP 7 · CONTEXT AUGMENTATION (prompt sent to the LLM)")
    print(build_prompt(args.question, results)[:1500] + "\n  [...]")
    if args.no_llm:
        return
    title("STEP 8 · ANSWER GENERATION")
    answer = get_answer(args.question, results)
    print(answer)
    print("\nSources:", [f"{s['source']} p.{s['page_number']}" for s in cited_sources(answer, results)])


if __name__ == "__main__":
    main()
