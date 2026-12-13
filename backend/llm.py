"""Pipeline steps 7-8: context augmentation and answer generation."""
import os
import re

from dotenv import load_dotenv
from groq import Groq

load_dotenv()
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

LLM_MODEL = "openai/gpt-oss-120b"
NOT_FOUND_MESSAGE = "I cannot find this in the provided documents."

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
def get_answer(question: str, chunks: list[dict]) -> str:
    """Step 8: generate the grounded answer with the LLM (Groq)."""
    if not chunks:
        return NOT_FOUND_MESSAGE
    response = client.chat.completions.create(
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
    return (response.choices[0].message.content or "").strip()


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
