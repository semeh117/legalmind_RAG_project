"""Document tool: the retriever of the classic RAG, unchanged, offered to the agent."""
from langchain_core.tools import tool

from agent.tools.evidence import id_tag, make_evidence

# Below this best score the search is probably off-topic. Measured on the corpus: the
# answerable golden questions score 0.33 or more, unrelated ones mostly under 0.30.
# Some unrelated questions score higher, so this is a hint for the LLM, never a filter.
WEAK_SIMILARITY = 0.30


def _retrieve(query: str) -> list[dict]:
    # Imported on first use: loading the embedding model takes several seconds.
    from retrieval import retrieve
    return retrieve(query)  # same Top-k as the classic RAG, so both stay comparable


def search(query: str) -> dict:
    """Never raises: a failure is reported in `error`."""
    query = query.strip()
    if not query:
        return make_evidence("document", query, [], "The search query is empty.")
    try:
        chunks = _retrieve(query)
    except Exception as e:  # ChromaDB and the embedding model raise many types
        return make_evidence("document", query, [], f"Document search failed ({type(e).__name__}).")
    items = [
        {
            "text": c["text"],
            "source": {"document": c["source"], "page": c["page_number"],
                       "chunk": c["chunk_number"], "similarity": c["similarity"]},
        }
        for c in chunks
    ]
    return make_evidence("document", query, items)


def format_evidence(evidence: dict) -> str:
    """Text given to the LLM."""
    if evidence["error"]:
        return f"{evidence['error']} Use another source or say that the documents are unavailable."
    items = evidence["items"]
    if not items:
        return "No document is indexed."
    text = "\n\n".join(
        f"{id_tag(i)}[{i['source']['document']}, p. {i['source']['page']}]\n{i['text']}" for i in items
    )
    if items[0]["source"]["similarity"] < WEAK_SIMILARITY:
        text = ("Weak match: these excerpts are probably off-topic. Rephrase the search with words "
                "a contract or guide would use, or use another source.\n\n" + text)
    return text


@tool("search_documents", response_format="content_and_artifact")
def search_documents(query: str) -> tuple[str, dict]:
    """Search the internal document corpus and return the 4 closest excerpts with document and page.
    Use it for rules, rights, definitions and contract terms.

    Documents:
    - Data_Engineer_Employment_Contract.pdf: NexTech's contract for the Data Engineer job ONLY
      (salary, bonus, PTO, remote work, severance, intellectual property)
    - EEOC_Know_Your_Rights_Workplace_Discrimination.pdf: who is protected, how to file a charge
    - EEOC_Small_Business_Preventing_Discrimination.pdf: employer duties, accommodation, mediation
    - OPM_2025_Guide_to_Telework_and_Remote_Work.pdf: telework rules for US FEDERAL agencies, not NexTech

    Write a short, specific query about one topic. For two topics, search twice.
    The documents contain no data about individual employees.
    """
    evidence = search(query)
    return format_evidence(evidence), evidence
