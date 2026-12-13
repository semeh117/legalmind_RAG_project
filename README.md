# ⚖️ LegalMind — AI Legal Document Assistant

> Stop drowning in legal documents. Ask questions, get answers — with the document and page they came from.

LegalMind is a **Retrieval-Augmented Generation (RAG)** application over a corpus of employment and workplace-rights documents (an employment contract, EEOC guidance on workplace discrimination, OPM's federal telework guide). Ask a question in plain language and get a concise answer grounded in the corpus, citing the document and page it came from — or an explicit *"I cannot find this in the provided documents"* when the corpus doesn't answer it.

The pipeline is measured, not just demoed: a golden dataset and an LLM-as-a-judge evaluation track retrieval and answer quality — and caught a real retrieval bug along the way ([see Evaluation](#-evaluation)).

---

## 📚 Corpus

Theme: **employment contracts, workplace rights and remote work**. 4 documents, 44 pages, all PDFs with extractable text, stored in [`corpus/`](corpus/).

| Document | Format | Pages | Source |
|---|---|---|---|
| `Data_Engineer_Employment_Contract.pdf` | PDF | 3 | Fictional sample contract written for this project (no real parties) |
| `EEOC_Know_Your_Rights_Workplace_Discrimination.pdf` | PDF | 2 | U.S. EEOC — https://www.eeoc.gov/sites/default/files/2023-06/22-088_EEOC_KnowYourRights6.12ScreenRdr.pdf |
| `EEOC_Small_Business_Preventing_Discrimination.pdf` | PDF | 2 | U.S. EEOC — https://www.eeoc.gov/sites/default/files/migrated_files/eeoc/publications/small_business_english.pdf |
| `OPM_2025_Guide_to_Telework_and_Remote_Work.pdf` | PDF | 37 | U.S. OPM — https://www.opm.gov/telework/documents-for-telework/2025-guide-to-telework-and-remote-work.pdf |

The EEOC and OPM documents are works of the U.S. federal government and are in the public domain.

---

##  How It Works

```
corpus/*.pdf ─► Loading ─► Parsing & cleaning ─► Chunking + metadata ─► Embeddings ─► ChromaDB (persistent)
                                                                                          │
User question ─► Embed question ─► Top-k cosine search ◄──────────────────────────────────┘
                                          │
                       Prompt (question + chunks with document/page) ─► gpt-oss-120b (Groq)
                                          │
                              Answer + cited sources (document, page)
```

### Where each pipeline step is implemented

| # | Step | File | Function(s) |
|---|---|---|---|
| 1 | Loading | `backend/ingestion.py` | `load_documents` (corpus folder) · `backend/main.py` `index_corpus`, `upload_pdf` |
| 2 | Parsing & preprocessing | `backend/ingestion.py` | `extract_text_from_pdf`, `find_repeated_lines`, `clean_text`, `preprocess_pages` |
| 3 | Chunking & metadata | `backend/ingestion.py` | `split_into_chunks` |
| 4 | Embeddings | `backend/embeddings.py` | `embed_chunks`, `embed_query` |
| 5 | Indexing & storage | `backend/retrieval.py` | `store`, `index_stats`, `list_documents` |
| 6 | Retrieval | `backend/retrieval.py` | `retrieve` |
| 7 | Context augmentation | `backend/llm.py` | `build_prompt`, `SYSTEM_PROMPT` |
| 8 | Answer generation | `backend/llm.py` | `get_answer`, `cited_sources`, `is_not_found` |
| — | API | `backend/main.py` | `/ask`, `/documents`, `/upload` |
| — | Interface | `frontend/app.py` | chat, sources, diagnostic mode, history |

### Key parameters

| Parameter | Value |
|---|---|
| Preprocessing | remove repeated headers/footers, page numbers, table-of-contents dot leaders; join words broken after a hyphen at line end (keeping the hyphen); normalize bullets and whitespace |
| Chunking | `RecursiveCharacterTextSplitter`, `chunk_size=1000`, `chunk_overlap=100` (characters), chunks < 200 chars dropped |
| Chunk metadata | `source` (document name), `page_number`, `chunk_number`, unique `chunk_id` |
| Chunks / vectors | 111 |
| Embedding model | `all-MiniLM-L6-v2`, 384 dimensions, normalized |
| Vector store | ChromaDB `PersistentClient`, HNSW index, cosine distance |
| Retrieval | cosine similarity, Top-k = 4 (adjustable 1-10 in the UI) |
| LLM | `openai/gpt-oss-120b` via Groq, temperature 0.1 |

---

##  Features

- **Chat interface** (Streamlit) with the conversation **history kept for the session**
- **Sources** under every answer: document name and page
- **Diagnostic mode**: shows the Top-k retrieved chunks with document, page, chunk number and similarity score
- **Insufficient information**: when the corpus doesn't answer, the app says so and shows no source
- **Corpus panel**: indexed documents, number of vectors, dimension, index type
- **Upload** extra PDFs from the sidebar; they are added to the persistent index
- **Pipeline inspection script** printing each step's intermediate results (see below)

---

##  Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| Frontend | Streamlit | Chat UI, expanders and sidebar in pure Python |
| Backend | FastAPI | Separates the RAG pipeline from the UI; auto-generated API docs |
| PDF processing | PyMuPDF (fitz) | Fast, accurate text extraction with page numbers |
| Chunking | LangChain Text Splitters | Recursive splitting keeps paragraphs and sentences together |
| Embedding model | `all-MiniLM-L6-v2` (Sentence Transformers) | Small, fast on CPU, good semantic search quality |
| Vector database | ChromaDB | Embedded, persistent, metadata filtering, no extra server |
| LLM | `openai/gpt-oss-120b` via Groq | Strong instruction following, very fast free API |
| Evaluation | DeepEval, judged by `qwen/qwen3.8-27b` via Groq | Standard RAG metrics with an independent judge |
| Containerization | Docker + Docker Compose | One-command reproducible setup |

---

##  Getting Started

You need a Groq API key (free at [console.groq.com](https://console.groq.com)).

### 1. Clone the repository
```bash
git clone https://github.com/semeh117/legalmind_RAG_project.git
cd legalmind_RAG_project
```

### 2. Set up environment variables
```bash
cp .env.example .env
```
Then put your key in `.env` (never commit this file):
```
GROQ_API_KEY=your_groq_api_key_here
```

### 3a. Run with Docker
```bash
docker-compose up --build
```

### 3b. Or run locally (Python 3.11+)
```bash
python -m venv venv
venv\Scripts\activate              # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

# terminal 1 — backend (indexes corpus/ on first start)
uvicorn main:app --app-dir backend --port 8000

# terminal 2 — frontend
streamlit run frontend/app.py
```

### 4. Open the app
| Service | URL |
|---------|-----|
| Streamlit UI | http://localhost:8501 |
| FastAPI docs | http://localhost:8000/docs |

On first start the backend indexes every PDF in `corpus/`; later starts reuse the persistent index. Each document stores a fingerprint (hash of the PDF and of the preprocessing code), so a changed PDF or a change to `ingestion.py` is re-indexed automatically, and a PDF removed from `corpus/` is removed from the index. Type a question in the chat box; turn on **Diagnostic mode** in the sidebar to see the retrieved chunks.

### Inspect each pipeline step
Prints the loaded documents, raw vs cleaned text, chunks with metadata, embedding dimension, index statistics, the Top-k chunks, the prompt and the answer:
```bash
cd backend
python inspect_pipeline.py --question "Does a telework agreement have to be in writing?"
python inspect_pipeline.py --question "..." --no-llm     # without calling the LLM
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Check server status |
| GET | `/documents` | Indexed documents, index statistics and pipeline configuration |
| POST | `/upload` | Upload and index a PDF |
| POST | `/ask` | Ask a question: returns `answer`, `found`, `sources` and the retrieved `chunks` |

Interactive documentation: `http://localhost:8000/docs`

---

##  Evaluation

### Method
- **Golden dataset** — 22 hand-written questions in [`golden_data.py`](backend/evaluation/golden_data.py), each with an expected answer and the expected source passage(s), copied word for word from the PDFs:
  - 10 about [`Data_Engineer_Employment_Contract.pdf`](corpus/Data_Engineer_Employment_Contract.pdf): direct lookups, multi-step reasoning (total compensation, severance after 3 years) and a question the contract does *not* answer (non-compete);
  - 12 over the whole corpus: 2 contract, 4 OPM telework guide, 2 per EEOC document, 1 multi-document question (contract + OPM) and 1 question absent from the corpus (federal minimum wage).
- **LLM-as-a-judge** — [DeepEval](https://github.com/confident-ai/deepeval) metrics scored by `qwen/qwen3.8-27b`, a different model family from the answering LLM so the judge isn't grading its own style.

| Metric | What it checks | Component |
|---|---|---|
| Contextual Recall | Did retrieval find everything the expected answer needs? | Retrieval |
| Contextual Precision | Are the retrieved chunks relevant, and ranked first? | Retrieval |
| Faithfulness | Is every claim in the answer supported by the retrieved text? | Generation |
| Answer Relevancy | Does the answer address the question? | Generation |

### Results

**1. Contract only (10 questions)**: the first version, when the contract was the only indexed document:

| Metric | top-K = 2 | **top-K = 4 + short-chunk filter** |
|---|---|---|
| Contextual Recall | 0.80 | **0.90** |
| Contextual Precision | 0.90 | **0.93** |
| Faithfulness | 0.97 | **0.94** |
| Answer Relevancy | 0.83 | **0.95** |

**2. Full corpus (4 documents, 111 chunks, 22 questions)**, top-K = 4:

| Metric | 10 contract questions | 12 new questions | **All 22** |
|---|---|---|---|
| Contextual Recall | 0.90 | 0.96 | **0.93** |
| Contextual Precision | 0.91 | 0.86 | **0.88** |
| Faithfulness | 1.00 | 0.97 | **0.98** |
| Answer Relevancy | 0.90 | 0.81 | **0.85** |

Run of December 13, 2026, measured just before the final review fixes (stricter page-number and table-of-contents cleaning, sources limited to cited pages). Those fixes keep the same 111 chunks and do not change what the judge scores.

### What the full-corpus run shows
- **Adding documents barely hurt the contract questions.** Recall stayed at 0.90 and Precision went from 0.93 to 0.91, even though retrieval now searches 111 chunks instead of 7.
- **Correct refusals are penalized by the metric.** Both absent-information questions (non-compete, minimum wage) are answered *"I cannot find this in the provided documents."* as intended, yet get Answer Relevancy 0.00 because the judge expects a factual answer. Without those 2 questions, Answer Relevancy is **0.93**.
- **Multi-document questions are the weak spot.** *"The contract says the data engineer works from home. According to the OPM guide, what is the official worksite of a remote worker?"* retrieves only the OPM passage, so the answer ignores the contract (Contextual Recall 0.50).
- **More documents means more competition for the Top-4.** The intellectual-property clause is still found, but ranked 3rd behind two less relevant chunks (Contextual Precision 0.33).
- **Some low scores come from the evaluation setup, not the app.** The judge only sees the chunk texts, without the document and page headers the LLM receives, so it flagged a correct citation *"[OPM_2025_Guide…, p. 11]"* as unsupported (Faithfulness 0.67). The severance question gets Contextual Recall 0.00 because its expected answer contains a computed figure ($33,750) that no chunk contains, while the generated answer ("three months of base salary") is correct.

### What the evaluation caught
With top-K = 2, *"Who owns the code and data pipelines the employee builds?"* got *"I cannot find this in the provided document"* — even though §5.2 Intellectual Property answers it. Ranking the chunks showed the clause in **4th place**, behind a 104-character signature block whose embedding sits close to any question about "the Company" and "the Employee". Raising top-K to 4 and dropping chunks under 200 characters fixed it: the answer now cites §5.2 correctly.

The small Faithfulness drop is the judge seeing *more* context and flagging that the total-compensation answer omits the stipend and RSUs — a real limitation, previously hidden.

### Choosing the judge
The first judge, a local `llama3.1:8b`, scored correct answers 0.00 — e.g. it called *"20 days of PTO per calendar year"* a contradiction of the contract. Switching to `qwen/qwen3.8-27b` took Faithfulness from **0.59 to 0.97 on the same answers**: the low scores were the judge's mistakes, not LegalMind's. Lesson: read the judge's reasons, not just the numbers, and use a judge at least as capable as the model it grades.

**Known limitations**
- The correct chunk is sometimes retrieved but ranked low (a reranker would help)
- Questions that need two documents often retrieve only one of them (hybrid search or multi-query retrieval would help)
- Multi-step questions whose facts live in different sections can miss one of them
- The answer occasionally over-states a clause (e.g. bonus paid "only if" metrics are met vs. "based on") or adds general legal knowledge not in the excerpts (e.g. "180 days after the discriminatory act")

### Run it yourself
Needs `GROQ_API_KEY` in `.env` (used for both the answers and the judge). The script indexes the whole corpus, so retrieval must find the contract among the other documents:
```bash
pip install -r requirements.txt deepeval
cd backend
python evaluation/test_pipeline.py
```
Per-question scores and the judge's reasons are written to `backend/evaluation/eval_results.json`.

---

##  Project Structure

```
legalmind/
├── backend/
│   ├── main.py              # FastAPI endpoints, corpus indexing at startup
│   ├── ingestion.py         # Steps 1-3: loading, parsing & cleaning, chunking
│   ├── embeddings.py        # Step 4: Sentence Transformer embeddings
│   ├── retrieval.py         # Steps 5-6: ChromaDB storage and Top-k search
│   ├── llm.py               # Steps 7-8: prompt and answer generation (Groq)
│   ├── inspect_pipeline.py  # Prints every step's intermediate results
│   ├── evaluation/
│   │   ├── golden_data.py   # Questions, expected answers, expected context
│   │   └── test_pipeline.py # Runs the pipeline and scores it with DeepEval
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app.py               # Streamlit chat UI
│   ├── requirements.txt
│   └── Dockerfile
├── corpus/                  # The 4 PDF documents (see Corpus)
├── requirements.txt         # All dependencies for a local run
├── docker-compose.yaml
├── .env.example
└── README.md
```

---

## 👤 Author

**Semah** — [@semeh117](https://github.com/semeh117)

Data Science & AI Engineering Student — École Polytechnique de Sousse
