"""Evidence ids ([D1], [S1], [W1]) and their readable form."""
import re

PREFIX = {"document": "D", "sql": "S", "web": "W"}

# [D1], [D1, S2], and the model's own variants such as 【D1】 or 【D1†L3】
_CITATION = re.compile(r"[\[【]\s*([DSW]\d+(?:\s*[,;]\s*[DSW]\d+)*)(?:†[^\]】]*)?\s*[\]】]")


def _key(kind: str, item: dict) -> tuple:
    s = item["source"]
    if kind == "document":
        return kind, s["document"], s["page"], s["chunk"]
    return kind, s["url"] if kind == "web" else s["query"]


def add_evidence(known: list[dict], found: dict) -> tuple[list[dict], list[dict]]:
    """Give each item found an id. An item already known keeps its id.
    Returns the complete evidence list, and the items to show to the LLM."""
    evidence = list(known)
    by_key = {_key(e["type"], e): e for e in evidence}
    shown = []
    for item in found["items"]:
        kind = found["type"]
        old = by_key.get(_key(kind, item))
        if old:  # the LLM has the text already: do not pay for it twice
            shown.append({**item, "id": old["id"], "text": "(same content as before)"})
            continue
        number = 1 + sum(e["type"] == kind for e in evidence)
        new = {"id": f"{PREFIX[kind]}{number}", "type": kind, **item}
        evidence.append(new)
        by_key[_key(kind, item)] = new
        shown.append(new)
    return evidence, shown


def clean_draft(text: str) -> str:
    """Remove the invisible characters the model sometimes writes inside a citation,
    and replace its narrow or non-breaking spaces by normal ones."""
    text = re.sub("[\u200b-\u200d\u2060\ufeff]", "", text)
    return re.sub("[\u00a0\u2009\u202f]", " ", text).strip()


def remove_citations(text: str) -> str:
    """For the memory: ids of an old question mean nothing for the next one."""
    return re.sub(r"[ \t]+([.,;:])", r"\1", _CITATION.sub("", text)).strip()


def cited_ids(text: str) -> list[str]:
    """Distinct ids cited in the text, in order."""
    ids = [i for group in _CITATION.findall(text) for i in re.split(r"\s*[,;]\s*", group)]
    return list(dict.fromkeys(ids))


def label(item: dict) -> str:
    s = item["source"]
    if item["type"] == "document":
        return f"[{s['document']}, p. {s['page']}]"
    if item["type"] == "sql":
        return f"[HR database: {', '.join(s['tables'])}]" if s["tables"] else "[HR database]"
    title = re.sub(r"[\[\]]", "", s["title"])
    return f"[{title[:70]}]({s['url'].replace('(', '%28').replace(')', '%29')})"


def make_readable(text: str, evidence: list[dict]) -> tuple[str, list[dict]]:
    """Replace the ids by document/page, table or link. Unknown ids are removed.
    Returns the text and the cited items."""
    by_id = {e["id"]: e for e in evidence}

    def replace(match):
        labels = [label(by_id[i]) for i in re.split(r"\s*[,;]\s*", match.group(1)) if i in by_id]
        # the model often glues the citation to the word before it
        return "".join(f" {name}" for name in dict.fromkeys(labels))

    readable = _CITATION.sub(replace, text)
    readable = re.sub(r"(?<=\S)[ \t]+([.,;:])", r"\1", readable)   # space before punctuation
    readable = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", readable).strip()
    return readable, [by_id[i] for i in cited_ids(text) if i in by_id]
