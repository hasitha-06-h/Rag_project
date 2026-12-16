"""Dashboard: upload a PDF, ask questions, see verified and cited answers."""
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import streamlit as st
from qdrant_client import QdrantClient, models

import verifier
from agent import search
from agentic import AgenticRetriever
from rag import EMBED_MODEL, load_chunks

# No fixed 60s pause in the dashboard. The Groq library retries short rate limits.
verifier.time = SimpleNamespace(sleep=lambda seconds: None)


@st.cache_resource(max_entries=2, show_spinner="Reading and indexing your PDF...")
def index_pdf(data: bytes, name: str):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(data)
    chunks = load_chunks(f.name)
    os.unlink(f.name)
    if not chunks:
        return None, 0
    for c in chunks:
        c["title"] = f"{name}, page {c['url'].split('page=')[1].split('&')[0]}"
    client = QdrantClient(":memory:")
    client.create_collection("notes", vectors_config=models.VectorParams(
        size=client.get_embedding_size(EMBED_MODEL), distance=models.Distance.COSINE))
    client.upload_collection(
        "notes",
        vectors=[models.Document(text=c["text"], model=EMBED_MODEL) for c in chunks],
        payload=chunks,
        ids=list(range(len(chunks))),
    )
    return client, len(chunks)


@st.cache_data(show_spinner="Searching, writing and checking claims...")
def answer(file_id: str, question: str, use_web: bool, _client):
    query = models.Document(text=question, model=EMBED_MODEL)
    hits = AgenticRetriever(_client).query_points("notes", query, 4).points
    sources = [h.payload for h in hits]
    if use_web:
        sources = search({"query": question, "sources": sources, "queries": []})["sources"]
    state = {"question": question, "sources": sources, "tokens": 0}
    state.update(verifier.write(state))
    state.update(verifier.verify(state))
    return state


st.set_page_config(page_title="Agentic Research Assistant", page_icon="🔎")
st.title("🔎 Agentic Research Assistant")
ask_tab, score_tab = st.tabs(["Ask", "Test scores"])

with ask_tab:
    upload = st.file_uploader("Upload a PDF", type="pdf")
    use_web = st.checkbox("Also search the web")
    if upload:
        data = upload.getvalue()
        client, count = index_pdf(data, upload.name)
        if not client:
            st.error("No text found. Scanned PDFs are not supported yet.")
        else:
            st.success(f"Indexed {count} pieces from {upload.name}")
            question = st.text_input("Your question")
            if st.button("Get answer", type="primary") and question.strip():
                start = time.time()
                try:
                    result = answer(hashlib.sha256(data).hexdigest(),
                                    question.strip(), use_web, client)
                except Exception as error:
                    st.error(f"Could not finish. Wait a minute and retry. {str(error)[:200]}")
                    st.stop()
                st.caption(f"Time: {time.time() - start:.1f}s · "
                           f"{len(result['verified'])} of {len(result['claims'])} claims passed")
                if not result["verified"]:
                    st.warning("No claim could be verified from the sources.")
                for n, claim in enumerate(result["verified"], 1):
                    source = result["sources"][claim["source"] - 1]
                    st.markdown(f"{claim['text']} **[{n}]**")
                    with st.expander(f"[{n}] {source['title']}"):
                        st.text(source["text"])
                        if source["url"].startswith("http"):
                            st.link_button("Open page", source["url"])

with score_tab:
    st.caption("Saved results from your notes-only test, not from the uploaded PDF.")
    for name in ["results.json", "agentic_results.json"]:
        path = Path(name)
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        known = [r for r in rows if not r["unanswerable"]]
        if not known:
            continue
        st.subheader(f"{name} ({len(rows)} questions)")
        a, b, c = st.columns(3)
        a.metric("Retrieval hit", f"{sum(r['retrieval_hit'] for r in known) / len(known):.0%}")
        b.metric("Correctness", f"{sum(r['correctness'] for r in known) / len(known):.0%}")
        c.metric("Relevance", f"{sum(r['relevant'] for r in known) / len(known):.0%}")
        st.dataframe(rows, column_order=["question", "correctness", "retrieval_hit"])