import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="LegalMind", page_icon="⚖️", layout="wide")


# ─────────────────────────────────────────────────────────────
# Session state: chat history and uploads already sent
# ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []          # [{"question", "answer", "found", "sources", "chunks"}]
if "uploaded" not in st.session_state:
    st.session_state.uploaded = set()      # names of files already sent to /upload


def fetch_documents():
    try:
        return requests.get(f"{API_URL}/documents", timeout=30).json()
    except requests.RequestException:
        return None


def error_detail(response, default):
    """Error message of a failed API call, whether or not the body is JSON."""
    try:
        return response.json().get("detail", default)
    except ValueError:
        return response.text[:300] or default


def render_sources(sources):
    if sources:
        st.markdown("**Sources:** " + " · ".join(
            f"📄 `{s['source']}` p. {s['page_number']}" for s in sources
        ))


def render_chunks(chunks):
    with st.expander(f"🔍 Diagnostic: {len(chunks)} retrieved chunks (Top-k)"):
        for c in chunks:
            st.markdown(
                f"**#{c['rank']}** · `{c['source']}` · page {c['page_number']} · "
                f"chunk {c['chunk_number']} · similarity **{c['similarity']:.3f}**"
            )
            st.text(c["text"])
            st.divider()


def render_answer(turn, diagnostic):
    if turn["found"]:
        st.markdown(turn["answer"])
        render_sources(turn["sources"])
    else:
        st.warning(f"⚠️ Insufficient information in the corpus. {turn['answer']}")
    if diagnostic:
        render_chunks(turn["chunks"])


# ─────────────────────────────────────────────────────────────
# Sidebar: corpus, upload, settings
# ─────────────────────────────────────────────────────────────
with st.sidebar:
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

    st.header("⚙️ Settings")
    diagnostic = st.toggle("Diagnostic mode (show retrieved chunks)", value=False)
    top_k = st.slider("Top-k", min_value=1, max_value=10, value=4)
    if st.button("🗑️ Clear history"):
        st.session_state.history = []
        st.rerun()


# ─────────────────────────────────────────────────────────────
# Main: chat with history
# ─────────────────────────────────────────────────────────────
st.title("⚖️ LegalMind")
st.caption("Ask questions about the legal corpus. Answers cite the document and page they come from.")

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        render_answer(turn, diagnostic)

question = st.chat_input("Type your legal question here...")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Analyzing documents..."):
            try:
                response = requests.post(
                    f"{API_URL}/ask", json={"question": question, "top_k": top_k}, timeout=120
                )
            except requests.RequestException as e:
                st.error(f"❌ Failed to get answer: {e}")
                st.stop()
        if response.status_code != 200:
            st.error(f"❌ {error_detail(response, 'Failed to get answer')}")
            st.stop()
        turn = {"question": question, **response.json()}
        st.session_state.history.append(turn)
        render_answer(turn, diagnostic)
