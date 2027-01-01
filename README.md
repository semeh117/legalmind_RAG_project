# ⚖️ LegalMind: Agentic RAG for employment law and HR

LegalMind answers questions about employment contracts, workplace rights and HR data. An agent built with **LangGraph** chooses its sources (**documents, SQL database, web**), combines them, checks its own answer, and shows where every fact comes from.

It extends a classic RAG, which is still in the application so that both can be compared.

| Example question | Sources the agent combines |
|---|---|
| How many PTO days does the contract give? | Documents |
| What is the average salary of remote employees per department? | SQL |
| What is the latest EEOC news on age discrimination? | Web |
| Which Data Engineers took more PTO than their contract allows? | Documents + SQL |
| How many employees are 40 or older, what protects them, and is there recent news? | All three |

**Contents:** [Features](#features) · [Architecture](#architecture) · [Installation](#installation) · [Usage](#usage) · [SQL database](#sql-database) · [Bonuses](#bonuses) · [Tests](#tests) · [Classic vs agentic](#classic-rag-vs-agentic-rag) · [Classic RAG](#the-classic-rag) · [Limits](#known-limits)

---

## Features

- **Dynamic tool choice**: the LLM decides which source to query, writes the search or the SQL, and can chain several searches
- **Reflection**: each draft is checked against the evidence, then corrected or searched again if needed
- **Memory**: follow-up questions such as "And how many of them are remote?" are understood
- **Guardrails**: off-topic requests, attacks and requests to change data are refused; SQL is read-only; employee names are never sent to the web
- **Traceability**: sources (page, SQL query and result, web link), agent steps, time, LLM calls and tokens for each answer
- **Three modes** in the interface: Agentic RAG, Classic RAG, Compliance audit
- **Bonuses**: MCP server and compliance agent

---

## Architecture

Single agent with three tools, built as an explicit LangGraph graph:

```mermaid
flowchart TD
    Q([Question]) --> G[guard]
    G -->|refused| R[refuse]
    G -->|accepted| A[agent]
    A -->|tool call| T[tools]
    T --> A
    T -.-> D[(Documents<br/>ChromaDB)]
    T -.-> S[(HR database<br/>SQLite, read-only)]
    T -.-> W((Web<br/>Tavily / DuckDuckGo))
    A -->|draft| C[reflect]
    C -->|rejected, with feedback| A
    C -->|accepted, or limit reached| F[finalize]
    F --> E([Answer + sources + trace])
    R --> E
```

| Node | Role | Model |
|---|---|---|
| `guard` | Fixed rules, then a classifier; rewrites follow-up questions | `gpt-oss-20b` |
| `agent` | Chooses a tool and writes its query, or drafts the answer | `gpt-oss-120b` |
| `tools` | Runs the tool, numbers the evidence, records the trace | none |
| `reflect` | Checks the citations in code, then asks a critic | `gpt-oss-120b` |
| `finalize` | Replaces evidence ids by readable sources | none |

**Limits per question:** 6 tool calls, 10 LLM calls, 2 rejected drafts, 3 searches in a row without result.

**Read-only SQL** is enforced in code, not in the prompt: the file is opened read-only, an allowlist accepts only reads on the three HR tables, and each query is limited to one statement, 50 rows and 2 seconds.

---

## Installation

You need Python 3.11 or later (tested with 3.13), or Docker, and:

| Key | Required | Where |
|---|---|---|
| `GROQ_API_KEY` | Yes | Free at [console.groq.com](https://console.groq.com) |
| `TAVILY_API_KEY` | No: DuckDuckGo is used without it | Free at [tavily.com](https://tavily.com) |

```bash
git clone https://github.com/semeh117/legalmind_RAG_project.git
cd legalmind_RAG_project
cp .env.example .env          # then write your keys in .env, and never commit this file
```

### Option 1: Docker

```bash
docker compose up --build
```

### Option 2: local

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Terminal 1, the backend (it indexes `corpus/` on first start):

```bash
uvicorn main:app --app-dir backend --port 8000
```

Terminal 2, the interface:

```bash
streamlit run frontend/app.py
```

The interface is at http://localhost:8501 and the API documentation at http://localhost:8000/docs.

The first start takes a few minutes: the embedding model is downloaded and the corpus is indexed. Later starts reuse the index, and only new or changed PDFs are indexed again.

---

## Usage

Choose a mode in the sidebar. In Agentic mode, tick the sources the agent may use. **Show the details** displays the steps of the agent, or the retrieved chunks in Classic mode.

With Groq's free limits, a question using several sources can wait up to a minute.

### API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/ask/agent` | Agentic RAG: `question`, optional `thread_id` (memory) and `enabled_tools` |
| POST | `/ask` | Classic RAG: `question`, `top_k` |
| DELETE | `/conversations/{thread_id}` | Forget a conversation |
| GET | `/compliance/rules` | Rules proposed for an audit |
| POST | `/compliance` | Audit one `rule`, for an optional `year` |
| GET | `/compliance/years` | Years with leave data |
| GET | `/documents` | Indexed documents and pipeline settings |
| POST | `/upload` | Add a PDF to the index |
| GET | `/health` | Server status |

---

## SQL database

Fictional HR data of NexTech Analytics Corp., the company of the sample contract: 5 departments, 25 employees, 63 leave requests.

```mermaid
erDiagram
    departments ||--o{ employees : "department_id"
    employees |o--o{ employees : "manager_id"
    employees ||--o{ leave_requests : "employee_id"
    departments { int id PK
        text name
        text location
        int annual_budget }
    employees { int id PK
        text full_name
        text birth_date
        text job_title
        int department_id FK
        int manager_id FK
        text hire_date
        int base_salary
        text work_mode
        int office_days_per_month
        text status }
    leave_requests { int id PK
        int employee_id FK
        text leave_type
        text start_date
        text end_date
        int working_days
        text status }
```

The database [`hr.db`](backend/data/hr.db) is included. To rebuild it from [`schema.sql`](backend/data/schema.sql) and [`seed.sql`](backend/data/seed.sql):

```bash
python backend/data/create_db.py
```

---

## Bonuses

### MCP server

[`mcp_server.py`](backend/mcp_server.py) offers the document and SQL tools to any MCP client, with the same protections as the agent. Demonstration with a separate client, without any LLM call (start the backend once before, so that the documents are indexed):

```bash
python backend/mcp_client_demo.py
```

### Compliance agent

The main agent answers questions; the [compliance agent](backend/agent/compliance.py) audits. For one rule, it finds the clause, writes the SQL that measures it for every employee covered, and gives a verdict per employee. The LLM reads and translates the rule, but **the verdict is computed by the code**, which first checks the quote, the limit and the list of employees.

Use the **Compliance audit** mode of the interface, or `POST /compliance`. Yearly rules are checked on the latest year with leave data (2026 in the sample database), or on the year you choose. In agentic mode, name the year in the question, for example "in 2026".

---

## Tests

The automated tests use a scripted LLM: they need no key and no quota.

```bash
python -m pytest backend/tests -q
```

They cover the database, the three tools, SQL attacks, the agent loop and its limits, reflection, guardrails, memory, the API, the MCP server and the compliance agent.

---

## Classic RAG vs Agentic RAG

Same LLM, chunks, Top-k and judge for both systems. The time spent waiting for Groq's rate limit is measured separately and excluded.

### Experiment A: same source (documents only), 8 questions

| Average per question | Classic RAG | Agent, documents only |
|---|---|---|
| Correctness | 0.94 | 0.94 |
| Relevance | 1.00 | 1.00 |
| Answers with an unsupported claim | 0 of 8 | 0 of 8 |
| Time | 0.7 s | 3.8 s |
| LLM calls | 1.0 | 5.9 |
| Tokens (input + output) | 1,218 | 9,561 |

On simple questions about documents, the agent gives the same quality at a much higher cost. The sample is small, so small differences would not be conclusive.

### Experiment B: value of the SQL and web sources, 10 questions

| Average per question | Classic RAG | Agent, three sources |
|---|---|---|
| Correctness (LLM judge) | 0.25 | 1.00 |
| Expected figures and names present (checked by code) | 1 of 10 | 10 of 10 |
| Expected sources used | - | 10 of 10 |
| Time | 0.7 s | 4.7 s |
| LLM calls | 1.0 | 6.2 |
| Tokens (input + output) | 1,165 | 12,188 |

The classic RAG has no access to the database or the web, so this experiment shows an **added capability**, not a better method.

![Correctness in both experiments](docs/charts/correctness.png)

![Cost per question](docs/charts/cost.png)

![Correctness by type of question](docs/charts/by_type.png)

**The judge is too generous.** Reading the answers next to their evidence shows errors that it missed:

- the classic RAG got 1 for finding no news (B4), and for claiming to have checked the web, which it cannot do (B9);
- the agent wrote that lawsuits were "the fewest in recent years", which is not in the extracts it had (B4), and compared a salary with only one of the market figures it had found (B8).

The critic has the opposite fault: it left 3 correct answers out of 10 without validation, after extra searches that did not help.

### Functional tests

12 tests with the real LLM, one for each requirement: every source, every combination, nothing found, web outage, off-topic question, attack and memory. All 12 pass. Results: [`functional_results.json`](backend/evaluation/functional_results.json).

### Run it

Groq's free plan allows 100 requests per day and per model, so the script saves each answer and can be resumed:

```bash
python backend/evaluation/compare.py run A
python backend/evaluation/compare.py run B
python backend/evaluation/compare.py judge
python backend/evaluation/compare.py summary
python backend/evaluation/charts.py
python backend/evaluation/functional_tests.py
```

Questions: [`agentic_data.py`](backend/evaluation/agentic_data.py). Answers: [`results.json`](backend/evaluation/results.json). Grades: [`scores.json`](backend/evaluation/scores.json).

---

## The classic RAG

### Corpus

Theme: **employment contracts, workplace rights and remote work**. 4 documents, 44 pages, all PDFs with extractable text, stored in [`corpus/`](corpus/).

| Document | Format | Pages | Source |
|---|---|---|---|
| `Data_Engineer_Employment_Contract.pdf` | PDF | 3 | Fictional sample contract written for this project (no real parties) |
| `EEOC_Know_Your_Rights_Workplace_Discrimination.pdf` | PDF | 2 | U.S. EEOC — https://www.eeoc.gov/sites/default/files/2023-06/22-088_EEOC_KnowYourRights6.12ScreenRdr.pdf |
| `EEOC_Small_Business_Preventing_Discrimination.pdf` | PDF | 2 | U.S. EEOC — https://www.eeoc.gov/sites/default/files/migrated_files/eeoc/publications/small_business_english.pdf |
| `OPM_2025_Guide_to_Telework_and_Remote_Work.pdf` | PDF | 37 | U.S. OPM — https://www.opm.gov/telework/documents-for-telework/2025-guide-to-telework-and-remote-work.pdf |

The EEOC and OPM documents are works of the U.S. federal government and are in the public domain.

### Pipeline

```
corpus/*.pdf ─► Loading ─► Cleaning ─► Chunking + metadata ─► Embeddings ─► ChromaDB (persistent)
                                                                                │
Question ─► Embed question ─► Top-k cosine search ◄─────────────────────────────┘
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

To print the result of each step:

```bash
cd backend
python inspect_pipeline.py --question "Does a telework agreement have to be in writing?" --no-llm
```

### Evaluation with DeepEval (before the agent)

#### Method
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

#### Results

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

#### What the full-corpus run shows
- **Adding documents barely hurt the contract questions.** Recall stayed at 0.90 and Precision went from 0.93 to 0.91, even though retrieval now searches 111 chunks instead of 7.
- **Correct refusals are penalized by the metric.** Both absent-information questions (non-compete, minimum wage) are answered *"I cannot find this in the provided documents."* as intended, yet get Answer Relevancy 0.00 because the judge expects a factual answer. Without those 2 questions, Answer Relevancy is **0.93**.
- **Multi-document questions are the weak spot.** *"The contract says the data engineer works from home. According to the OPM guide, what is the official worksite of a remote worker?"* retrieves only the OPM passage, so the answer ignores the contract (Contextual Recall 0.50).
- **More documents means more competition for the Top-4.** The intellectual-property clause is still found, but ranked 3rd behind two less relevant chunks (Contextual Precision 0.33).
- **Some low scores come from the evaluation setup, not the app.** The judge only sees the chunk texts, without the document and page headers the LLM receives, so it flagged a correct citation *"[OPM_2025_Guide…, p. 11]"* as unsupported (Faithfulness 0.67). The severance question gets Contextual Recall 0.00 because its expected answer contains a computed figure ($33,750) that no chunk contains, while the generated answer ("three months of base salary") is correct.

#### What the evaluation caught
With top-K = 2, *"Who owns the code and data pipelines the employee builds?"* got *"I cannot find this in the provided document"* — even though §5.2 Intellectual Property answers it. Ranking the chunks showed the clause in **4th place**, behind a 104-character signature block whose embedding sits close to any question about "the Company" and "the Employee". Raising top-K to 4 and dropping chunks under 200 characters fixed it: the answer now cites §5.2 correctly.

The small Faithfulness drop is the judge seeing *more* context and flagging that the total-compensation answer omits the stipend and RSUs — a real limitation, previously hidden.

#### Choosing the judge
The first judge, a local `llama3.1:8b`, scored correct answers 0.00 — e.g. it called *"20 days of PTO per calendar year"* a contradiction of the contract. Switching to `qwen/qwen3.8-27b` took Faithfulness from **0.59 to 0.97 on the same answers**: the low scores were the judge's mistakes, not LegalMind's. Lesson: read the judge's reasons, not just the numbers, and use a judge at least as capable as the model it grades.

**Known limitations**
- The correct chunk is sometimes retrieved but ranked low (a reranker would help)
- Questions that need two documents often retrieve only one of them (hybrid search or multi-query retrieval would help)
- Multi-step questions whose facts live in different sections can miss one of them
- The answer occasionally over-states a clause (e.g. bonus paid "only if" metrics are met vs. "based on") or adds general legal knowledge not in the excerpts (e.g. "180 days after the discriminatory act")

#### Run it yourself
Needs `GROQ_API_KEY` in `.env` (used for both the answers and the judge). The script indexes the whole corpus, so retrieval must find the contract among the other documents:
```bash
pip install -r requirements.txt deepeval
cd backend
python evaluation/test_pipeline.py
```
Per-question scores and the judge's reasons are written to `backend/evaluation/eval_results.json`.

---

## Known limits

- No user login: anyone who can open the application can read every salary. A real product would need access rights.
- The critic and the judge are LLMs, so they can be wrong. Check the sources before relying on an answer.
- The agent sometimes repeats similar document searches for information that does not exist.
- The compliance agent assumes that the sample contract covers every Data Engineer. Its verdicts must be confirmed by a person.
- Answers are general information, not legal advice.

---

## Project structure

```
legalmind/
├── backend/
│   ├── agent/
│   │   ├── graph.py          # LangGraph graph: nodes, edges, run_agent
│   │   ├── state.py          # State and limits
│   │   ├── prompts.py        # All the prompts
│   │   ├── guardrails.py     # Rules, classifier, privacy filter
│   │   ├── reflection.py     # Citation checks and critic
│   │   ├── memory.py         # Conversations saved in SQLite
│   │   ├── citations.py      # Evidence ids and readable sources
│   │   ├── llm_client.py     # Groq calls: retries, tokens, time
│   │   ├── compliance.py     # Bonus: compliance agent
│   │   └── tools/            # documents.py, sql.py, web.py
│   ├── data/                 # schema.sql, seed.sql, create_db.py, hr.db
│   ├── evaluation/
│   │   ├── agentic_data.py   # Questions of the comparison
│   │   ├── compare.py        # Classic vs agentic comparison
│   │   ├── charts.py         # Charts of the comparison
│   │   ├── functional_tests.py  # 12 tests with the real LLM
│   │   ├── golden_data.py    # 22 questions of the first evaluation
│   │   └── test_pipeline.py  # First evaluation, with DeepEval
│   ├── tests/                # Automated tests
│   ├── main.py               # FastAPI endpoints
│   ├── ingestion.py, embeddings.py, retrieval.py, llm.py   # Classic RAG
│   ├── mcp_server.py         # Bonus: MCP server
│   ├── mcp_client_demo.py    # Bonus: MCP demonstration
│   └── inspect_pipeline.py   # Prints every step of the classic RAG
├── frontend/app.py           # Streamlit interface
├── corpus/                   # The 4 PDF documents
├── docs/charts/              # Charts of the comparison
├── requirements.txt
└── docker-compose.yaml
```

---

## Author

**Semah**, [@semeh117](https://github.com/semeh117)

Data Science & AI Engineering Student, École Polytechnique de Sousse
