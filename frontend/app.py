import os
import uuid

import requests
import streamlit as st

# not "localhost": on Windows it is tried over IPv6 first, which adds 2 s to every call
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
AGENTIC, CLASSIC, AUDIT = "Agentic RAG", "Classic RAG", "Compliance audit"
TOOLS = {
    "search_documents": "📄 Documents",
    "query_hr_database": "🗄️ HR database",
    "search_web": "🌐 Web",
}

st.set_page_config(page_title="LegalMind", page_icon="⚖️", layout="wide")


# ─────────────────────────────────────────────────────────────
# Session state: chat history, agent conversation, uploads already sent
# ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []          # [{"mode", "typed", ...reply of the API}]
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())  # the agent's memory of this conversation
if "audits" not in st.session_state:
    st.session_state.audits = []           # reports of the last compliance audit
if "uploaded" not in st.session_state:
    st.session_state.uploaded = set()      # names of files already sent to /upload


def fetch_documents():
    try:
        response = requests.get(f"{API_URL}/documents", timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def error_detail(response, default):
    """Error message of a failed API call, whether or not the body is JSON."""
    try:
        detail = response.json().get("detail", default)
        return detail if isinstance(detail, str) else default
    except ValueError:
        return response.text[:300] or default


def safe(text):
    """Streamlit reads '$135,000 ... $141,000' as a formula: escape the dollars."""
    return text.replace("$", "\\$")


def start_new_conversation():
    try:
        requests.delete(f"{API_URL}/conversations/{st.session_state.thread_id}", timeout=10)
    except requests.RequestException:
        pass  # the new id below is enough to start afresh
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []


# ─────────────────────────────────────────────────────────────
# Rendering
# ─────────────────────────────────────────────────────────────
def render_metrics(m):
    text = (f"⏱️ {m['total_seconds']:.1f} s · {m['llm_calls']} LLM call{'s' if m['llm_calls'] != 1 else ''} · "
            f"{m['input_tokens'] + m['output_tokens']:,} tokens")
    if m["wait_seconds"] >= 1:
        text += f" · plus {m['wait_seconds']:.0f} s waiting for Groq's rate limit"
    st.caption(text)


def render_chunks(chunks):
    with st.expander(f"🔍 Diagnostic: {len(chunks)} retrieved chunks (Top-k)"):
        for c in chunks:
            st.markdown(
                f"**#{c['rank']}** · `{c['source']}` · page {c['page_number']} · "
                f"chunk {c['chunk_number']} · similarity **{c['similarity']:.3f}**"
            )
            st.text(c["text"])
            st.divider()


def render_classic(turn, diagnostic):
    if turn["found"]:
        st.markdown(safe(turn["answer"]))
        if turn["sources"]:
            st.markdown("**Sources:** " + " · ".join(
                f"📄 `{s['source']}` p. {s['page_number']}" for s in turn["sources"]
            ))
    else:
        st.warning(f"⚠️ Insufficient information in the corpus. {safe(turn['answer'])}")
    render_metrics(turn["metrics"])
    if diagnostic:
        render_chunks(turn["chunks"])


def render_agent_sources(sources):
    with st.expander(f"📚 Sources ({len(sources)})"):
        for s in sources:
            origin = s["source"]
            if s["type"] == "document":
                st.markdown(f"📄 **{origin['document']}**, page {origin['page']}")
                st.text(s["text"])
            elif s["type"] == "sql":
                st.markdown(f"🗄️ **HR database**: {', '.join(origin['tables'])}")
                st.code(origin["query"], language="sql", wrap_lines=True)
                table = s["table"]
                st.dataframe([dict(zip(table["columns"], row)) for row in table["rows"]], hide_index=True)
            else:
                date = f" ({origin['date']})" if origin["date"] else ""
                title = origin["title"].replace("[", "(").replace("]", ")")
                st.markdown(f"🌐 [{safe(title)}](<{origin['url']}>){date}")
                st.text(s["text"])


def render_trace(trace):
    icons = {"guard": "🛡️", "agent": "🤖", "tools": "🔧", "reflect": "🔎", "check": "⚖️"}
    with st.expander(f"🧭 Steps of the agent ({len(trace)})"):
        for t in trace:
            cost = [f"{t['seconds']} s"] if "seconds" in t else []
            cost += [f"{t['tokens']:,} tokens"] if "tokens" in t else []
            action = TOOLS.get(t["action"], t["action"])
            st.markdown(f"**{t['step']}.** {icons[t['node']]} {t['node']}: {action}"
                        + (f" · {' · '.join(cost)}" if cost else ""))
            for name, value in t.get("input", {}).items():
                st.code(str(value), language="sql" if name == "sql" else None, wrap_lines=True)
            if t.get("error"):
                st.caption(f"⚠️ {safe(t['error'])}")
            elif t.get("result"):
                st.text(t["result"])


def render_agent(turn, diagnostic):
    if turn["blocked"]:
        st.warning(f"🛡️ {turn['answer']}")
    elif turn["error"]:
        st.error(turn["answer"])
    else:
        if turn["question"] != turn["typed"]:
            st.caption(f"Understood as: {safe(turn['question'])}")
        st.markdown(safe(turn["answer"]))
        if turn["verified"]:
            st.caption("✅ Checked against the sources by the reflection step")
        else:
            st.caption("⚠️ Not validated by the reflection step: check the sources")
        if turn["notice"]:
            st.caption(f"ℹ️ {turn['notice']}")
    render_metrics(turn["metrics"])
    if turn["sources"]:
        render_agent_sources(turn["sources"])
    if diagnostic:
        render_trace(turn["trace"])


def render_audit(report, diagnostic):
    st.subheader(report["rule"])
    if report["status"] == "checked":
        broken = sum(not r["compliant"] for r in report["results"])
        summary = f"{broken} of {len(report['results'])} employees ({report['job_title']}) outside the rule"
        (st.error if broken else st.success)(summary)
        clause = report["clause"]
        st.markdown(f"📄 **{clause['document']}**, page {clause['page']}: “{safe(clause['quote'])}”")
        sign = {"at_least": "at least", "at_most": "at most", "equal": "exactly"}[report["comparison"]]
        st.caption(safe(f"Compliant: {sign} {report['limit']:,g} {report['unit']}")
                   + (f" · Year checked: {report['year']}" if report["year"] else ""))
        st.dataframe([{
            "Verdict": "✅ Compliant" if r["compliant"] else "❌ Outside the rule", "Employee": r["employee"],
            "Value": r["value"], "Difference with the limit": r["difference"],
        } for r in report["results"]], hide_index=True)
        with st.expander("🗄️ SQL query used"):
            st.code(report["sql"], language="sql", wrap_lines=True)
    elif report["status"] == "not_checkable":
        st.info(f"This rule cannot be checked. {safe(report['reason'])}")
    else:
        st.warning(f"No verdict. {safe(report['reason'])}")
    render_metrics(report["metrics"])
    if diagnostic and report["trace"]:
        render_trace(report["trace"])


def audit_page(diagnostic):
    st.caption("The agent finds the clause and measures it in the HR database. "
               "The verdict is a comparison made by the program, to be confirmed by a person.")
    try:
        rules = requests.get(f"{API_URL}/compliance/rules", timeout=10).json()
        years = requests.get(f"{API_URL}/compliance/years", timeout=10).json()
    except requests.RequestException:
        st.error("Backend unreachable at " + API_URL)
        return
    with st.form("audit"):
        chosen = [rule for rule in rules if st.checkbox(rule, value=True)]
        other = st.text_input("Another rule (optional)", placeholder="Example: performance bonus")
        year = st.selectbox("Year checked (leave rules only)", years, help="Years with leave data in the HR database")
        run = st.form_submit_button("⚖️ Run the audit")
    if run:
        st.session_state.audits = []
        for rule in chosen + ([other.strip()] if other.strip() else []):
            with st.spinner(f"Checking: {rule}"):
                try:
                    response = requests.post(f"{API_URL}/compliance", json={"rule": rule, "year": year}, timeout=600)
                    response.raise_for_status()
                    st.session_state.audits.append(response.json())
                except requests.RequestException as e:
                    st.error(f"❌ Audit failed: {e}")
    for report in st.session_state.audits:
        render_audit(report, diagnostic)


def render_turn(turn, diagnostic):
    st.caption(turn["mode"])
    (render_agent if turn["mode"] == AGENTIC else render_classic)(turn, diagnostic)


# ─────────────────────────────────────────────────────────────
# Sidebar: mode, corpus, upload, settings
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🧠 Mode")
    mode = st.radio("How to answer", [AGENTIC, CLASSIC, AUDIT], label_visibility="collapsed", captions=[
        "Chooses its sources, checks its answer, remembers the conversation",
        "One search in the documents, one answer, no memory",
        "Checks a rule of the contract for every employee it covers",
    ])
    if mode == AGENTIC:
        enabled = [name for name, label in TOOLS.items() if st.checkbox(label, value=True, key=name)]
        if not enabled:
            st.warning("Choose at least one source.")
    elif mode == CLASSIC:
        top_k = st.slider("Top-k", min_value=1, max_value=10, value=4)

    st.header("⚙️ Settings")
    diagnostic = st.toggle("Show the details (agent steps, retrieved chunks)", value=False)
    if st.button("🗑️ New conversation"):
        start_new_conversation()
        st.rerun()

    st.header("📚 Corpus")
    info = fetch_documents()
    if info is None:
        st.error("Backend unreachable at " + API_URL)
    else:
        docs = info["documents"]
        if docs:
            for d in docs:
                st.markdown(f"- `{d['source']}`: {d['chunks']} chunks")
        else:
            st.info("No document indexed yet.")
        idx = info["index"]
        st.caption(
            f"{idx['vectors']} vectors · dim {idx['dimension']} · "
            f"{idx['vector_store']} ({idx['index_type']}, {idx['distance']})"
        )

    st.header("➕ Add a PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    # Streamlit reruns the script on every interaction: send each file only once.
    if uploaded_file is not None and uploaded_file.name not in st.session_state.uploaded:
        try:
            with st.spinner("Processing your document..."):
                response = requests.post(
                    f"{API_URL}/upload",
                    files={"file": (uploaded_file.name, uploaded_file, "application/pdf")},
                    timeout=300,
                )
        except requests.RequestException as e:
            st.error(f"❌ Upload failed: {e}")
        else:
            if response.status_code == 200:
                # remembered only on success, so a failed upload can be retried
                st.session_state.uploaded.add(uploaded_file.name)
                st.success(response.json()["message"])
                st.rerun()
            else:
                st.error(f"❌ {error_detail(response, 'Failed to process document')}")


# ─────────────────────────────────────────────────────────────
# Main: chat with history
# ─────────────────────────────────────────────────────────────
st.title("⚖️ LegalMind")
st.caption("Ask about employment contracts, workplace rights and NexTech's HR data. Answers cite their sources.")

if mode == AUDIT:
    audit_page(diagnostic)
    st.stop()

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(safe(turn["typed"]))
    with st.chat_message("assistant"):
        render_turn(turn, diagnostic)

question = st.chat_input("Type your question here...", disabled=mode == AGENTIC and not enabled)
if question:
    with st.chat_message("user"):
        st.markdown(safe(question))
    with st.chat_message("assistant"):
        if mode == AGENTIC:
            path, waiting = "/ask/agent", "Searching and checking... this can take a minute."
            body = {"question": question, "thread_id": st.session_state.thread_id, "enabled_tools": enabled}
        else:
            path, waiting = "/ask", "Analyzing documents..."
            body = {"question": question, "top_k": top_k}
        with st.spinner(waiting):
            try:
                # long timeout: several calls may each wait for Groq's rate limit
                response = requests.post(f"{API_URL}{path}", json=body, timeout=600)
            except requests.RequestException as e:
                st.error(f"❌ Failed to get answer: {e}")
                st.stop()
        if response.status_code != 200:
            st.error(f"❌ {error_detail(response, 'Failed to get answer')}")
            st.stop()
        turn = {"mode": mode, "typed": question, **response.json()}
        st.session_state.history.append(turn)
        render_turn(turn, diagnostic)
