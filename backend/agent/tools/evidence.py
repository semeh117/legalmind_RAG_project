"""Common format of what the three tools hand to the rest of the agent."""


def make_evidence(kind: str, query: str, items: list[dict], error: str | None = None, **details) -> dict:
    """kind: 'document', 'sql' or 'web'. Each item is {"text", "source"}; `source` holds what
    is needed to cite it. `error` is set only when the tool failed, not when it found nothing."""
    return {"type": kind, "query": query, "items": items, "error": error, **details}


def id_tag(item: dict) -> str:
    """'[D1] ' once the agent has numbered the item, nothing before."""
    return f"[{item['id']}] " if "id" in item else ""
