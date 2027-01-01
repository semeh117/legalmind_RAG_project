"""FastAPI backend: runs the full RAG pipeline."""
import hashlib
import os
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from groq import APIError, RateLimitError
from pydantic import BaseModel, Field

import ingestion
from agent.compliance import DEFAULT_RULES, audit_rule, leave_years
from agent.graph import run_agent
from agent.memory import forget
from embeddings import EMBEDDING_DIM, MODEL_NAME, embed_chunks
from ingestion import CHUNK_OVERLAP, CHUNK_SIZE, CORPUS_DIR, load_documents, process_pdf
from llm import LLM_MODEL, answer_with_metrics, cited_sources, is_not_found
from retrieval import (TOP_K, delete_document, index_stats, list_documents, retrieve,
                       sources_with_origin, store, stored_fingerprint)

# Changes whenever the parsing/cleaning/chunking code or the embedding model changes,
# so every document is re-indexed with the new pipeline instead of keeping stale chunks.
with open(ingestion.__file__, "rb") as f:
    PIPELINE_HASH = hashlib.sha256(f.read() + MODEL_NAME.encode()).hexdigest()


def fingerprint(path: str) -> str:
    """Hash of the file content and of the pipeline that builds its chunks."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read() + PIPELINE_HASH.encode()).hexdigest()


def index_pdf(path: str, source: str, origin: str) -> int:
    """Steps 2 to 5 for one PDF, replacing any older version of it.
    Returns the number of chunks indexed."""
    fp = fingerprint(path)
    chunks = process_pdf(path, source)
    if not chunks:  # no extractable text: leave any previous version untouched
        return 0
    for chunk in chunks:
        chunk["fingerprint"], chunk["origin"] = fp, origin
    delete_document(source)
    store(embed_chunks(chunks))
    return len(chunks)


def index_corpus() -> None:
    """Step 1: load every PDF of the corpus folder; index new or changed ones and
    remove the chunks of corpus documents that were deleted from the folder."""
    present = set()
    for path in load_documents(CORPUS_DIR):
        source = os.path.basename(path)
        present.add(source)
        if stored_fingerprint(source) == fingerprint(path):
            print(f"[corpus] up to date: {source}")
            continue
        n = index_pdf(path, source, origin="corpus")
        print(f"[corpus] indexed {source}: {n} chunks" + ("" if n else "  (WARNING: no extractable text)"))
    for source in sources_with_origin("corpus") - present:
        delete_document(source)
        print(f"[corpus] removed (no longer in corpus/): {source}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    index_corpus()
    yield


app = FastAPI(title="LegalMind API", lifespan=lifespan)


class QuestionRequest(BaseModel):
    question: str
    top_k: int = TOP_K


# A conversation id chosen by the client: long and random, so that it cannot be guessed.
ThreadId = Annotated[str, Field(pattern=r"^[A-Za-z0-9-]{16,64}$")]


class AgentRequest(BaseModel):
    question: str
    thread_id: ThreadId | None = None
    enabled_tools: list[Literal["search_documents", "query_hr_database", "search_web"]] | None = Field(
        default=None, min_length=1)


@app.get("/health")
def health():
    """Check if server is running."""
    return {"status": "LegalMind is running!"}


@app.get("/documents")
def documents():
    """Indexed documents and index statistics."""
    return {
        "documents": list_documents(),
        "index": index_stats(),
        "config": {
            "embedding_model": MODEL_NAME,
            "embedding_dim": EMBEDDING_DIM,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "chunk_unit": "characters",
            "top_k": TOP_K,
            "llm": LLM_MODEL,
        },
    }


# The endpoints below are plain `def` (not `async def`): their work (embeddings,
# ChromaDB, the Groq client) is blocking, so FastAPI runs them in its threadpool
# and /health keeps answering while a question or an upload is processed.

@app.post("/upload")
def upload_pdf(file: UploadFile = File(...)):
    """Receive a PDF, process it and add it to the index (replacing an older
    version with the same name)."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed")
    source = os.path.basename(file.filename)

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name
    try:
        if stored_fingerprint(source) == fingerprint(temp_path):
            return {"message": f"{source} is already indexed", "chunks": 0}
        n = index_pdf(temp_path, source, origin="upload")
    finally:
        os.remove(temp_path)
    if n == 0:
        raise HTTPException(status_code=422, detail="No extractable text found (scanned PDF?)")
    return {"message": f"Successfully processed {n} chunks from {source}", "chunks": n}


@app.post("/ask")
def ask_question(request: QuestionRequest):
    """Retrieve the Top-k chunks, generate the answer and return its sources."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Empty question")
    start = time.perf_counter()
    chunks = retrieve(question, top_k=max(1, min(request.top_k, 10)))
    try:
        answer, metrics = answer_with_metrics(question, chunks)
    except RateLimitError:
        raise HTTPException(status_code=503, detail="Groq's rate limit is reached, please try again later.")
    except APIError as e:
        raise HTTPException(status_code=502, detail=f"The LLM is unavailable ({type(e).__name__}).")
    metrics["total_seconds"] = time.perf_counter() - start - metrics["wait_seconds"]
    if not answer:
        raise HTTPException(status_code=502, detail="The LLM returned an empty answer, please try again.")
    return {
        "answer": answer,
        "found": not is_not_found(answer),
        "sources": cited_sources(answer, chunks),
        "chunks": chunks,  # shown in the UI's diagnostic mode
        "metrics": metrics,
    }


@app.post("/ask/agent")
def ask_agent(request: AgentRequest):
    """Let the agent choose its sources. A refusal or an LLM failure is a normal reply:
    see `blocked` and `error`, and `trace` for the steps done before it."""
    state = run_agent(request.question, enabled_tools=request.enabled_tools, thread_id=request.thread_id)
    keys = ("answer", "sources", "trace", "metrics", "question", "verified", "blocked", "error",
            "limit_reached", "notice")
    return {key: state[key] for key in keys}


class AuditRequest(BaseModel):
    rule: str
    year: int | None = Field(None, ge=2000, le=2100)  # default: latest year with leave data


@app.get("/compliance/rules")
def compliance_rules():
    """Rules proposed for an audit."""
    return DEFAULT_RULES


@app.get("/compliance/years")
def compliance_years():
    """Years with leave data, latest first."""
    return leave_years()


@app.post("/compliance")
def check_compliance(request: AuditRequest):
    """Compliance agent: check one rule for every employee it covers. See `status` and `reason`."""
    return audit_rule(request.rule, year=request.year)


@app.delete("/conversations/{thread_id}", status_code=204)
def delete_conversation(thread_id: ThreadId):
    """Forget a conversation with the agent."""
    forget(thread_id)
