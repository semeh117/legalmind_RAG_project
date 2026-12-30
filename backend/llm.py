"""Pipeline steps 7-8: context augmentation and answer generation."""
import os
import re
import time

from dotenv import load_dotenv
from groq import Groq, RateLimitError

load_dotenv()
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

LLM_MODEL = "openai/gpt-oss-120b"
NOT_FOUND_MESSAGE = "I cannot find this in the provided documents."

MAX_WAIT = 90.0  # seconds; a longer rate-limit wait means the daily quota is used up

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM_PROMPT = f"""You are LegalMind, a legal document assistant.
Answer the user's question using ONLY the numbered document excerpts you are given.

RULES:
- Be clear, simple and well organized, 5 lines maximum.
- After each fact, cite its excerpt as [document, p. N], using the document name and page shown in the excerpt header.
- Never use outside knowledge and never cite a document or page that is not in the excerpts.
- If the excerpts do not contain the answer, reply exactly: "{NOT_FOUND_MESSAGE}"
"""


# ─────────────────────────────────────────────────────────────
# Step 7 — Context augmentation
# ─────────────────────────────────────────────────────────────
def build_prompt(question: str, chunks: list[dict]) -> str:
    """Step 7: insert the retrieved chunks (with their source and page) and
    the question into the user prompt."""
    context = "\n\n".join(
        f"[Excerpt {c['rank']} | {c['source']}, p. {c['page_number']}]\n{c['text']}"
        for c in chunks
    )
    return f"""DOCUMENT EXCERPTS:
{context}

QUESTION: {question}"""


# ─────────────────────────────────────────────────────────────
# Step 8 — Answer generation
# ─────────────────────────────────────────────────────────────
def _complete(metrics: dict, **request):
    """One Groq request. Waits for the rate limit here rather than inside the client,
    so that the waiting time is measured, as it is for the agent."""
    while True:
        start = time.perf_counter()
        try:
            return client.with_options(max_retries=0).chat.completions.create(**request)
        except RateLimitError as e:
            pause = max(float(e.response.headers.get("retry-after", 10)), 1.0)
            if metrics["wait_seconds"] + pause > MAX_WAIT:
                raise
        finally:
            metrics["llm_seconds"] += time.perf_counter() - start
        time.sleep(pause)
        metrics["wait_seconds"] += pause


def answer_with_metrics(question: str, chunks: list[dict]) -> tuple[str, dict]:
    """Step 8: generate the grounded answer with the LLM (Groq), and measure what it costs."""
    metrics = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "llm_seconds": 0.0, "wait_seconds": 0.0}
    if not chunks:
        return NOT_FOUND_MESSAGE, metrics
    response = _complete(
        metrics,
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, chunks)},
        ],
        temperature=0.1,
        # gpt-oss reasons before answering; a tight budget can leave content empty
        max_tokens=2000,
    )
    # content can be None when the token budget is used up by reasoning;
    # the caller turns an empty answer into an error.
    metrics["llm_calls"] = 1
    if response.usage:
        metrics["input_tokens"] = response.usage.prompt_tokens
        metrics["output_tokens"] = response.usage.completion_tokens
    return (response.choices[0].message.content or "").strip(), metrics


def get_answer(question: str, chunks: list[dict]) -> str:
    """The answer alone."""
    return answer_with_metrics(question, chunks)[0]


# Ways the model phrases "the corpus does not answer this", even when it does not
# reproduce NOT_FOUND_MESSAGE word for word.
NOT_FOUND_PATTERNS = [
    r"can(?:not|'t|’t) find (?:this|that|it|any information)[^.]* in the (?:provided )?(?:documents?|excerpts?)",
    r"(?:documents?|excerpts?) (?:do|does) not (?:contain|mention|provide|include|address)",
    r"no information (?:about|on|regarding)[^.]* in the (?:provided )?(?:documents?|excerpts?)",
]


def is_not_found(answer: str) -> bool:
    """True when the model reported that the corpus does not contain the answer."""
    text = answer.lower()
    return any(re.search(p, text) for p in NOT_FOUND_PATTERNS)


def cited_sources(answer: str, chunks: list[dict]) -> list[dict]:
    """Sources to display: the distinct (document, page) pairs of the retrieved
    chunks that the answer explicitly cites. Empty when the model found no answer
    or cites nothing, so no source is ever shown that the answer did not use
    (the retrieved chunks stay visible in the diagnostic mode)."""
    if is_not_found(answer):
        return []
    # The LLM often writes "p. 3" (narrow no-break space): normalize spaces first.
    text = re.sub(r"[    ]", " ", answer)
    cited = [
        c for c in chunks
        if re.search(rf"{re.escape(c['source'])},\s*p\.\s*{c['page_number']}\b", text)
        or re.search(rf"Excerpt\s*{c['rank']}\b", text)
    ]
    seen, sources = set(), []
    for c in cited:
        key = (c["source"], c["page_number"])
        if key not in seen:
            seen.add(key)
            sources.append({"source": c["source"], "page_number": c["page_number"]})
    return sources
