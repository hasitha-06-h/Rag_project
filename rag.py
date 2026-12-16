"""Step 5: search your own PDF with Qdrant, plus the web."""
import sys

from langgraph.graph import END, START, StateGraph
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

from agent import reflect, search
from planner import plan, research, route
from verifier import VerifyState, report, verify, write

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small free model that runs on your computer


def load_chunks(path="notes.pdf", size=700, overlap=100):
    """Cut each page into small overlapping pieces."""
    chunks = []
    for page_no, page in enumerate(PdfReader(path).pages, 1):
        text = " ".join((page.extract_text() or "").split())
        for start in range(0, len(text), size - overlap):
            chunks.append({
                "url": f"{path}#page={page_no}&part={start}",
                "title": f"{path}, page {page_no}",
                "text": text[start:start + size],
            })
    return chunks


def build_index():
    chunks = load_chunks()
    if not chunks:
        sys.exit("No text found in notes.pdf. It may be a scanned PDF.")
    client = QdrantClient(":memory:")  # rebuilt on every run, no server needed
    client.create_collection(
        "notes",
        vectors_config=models.VectorParams(
            size=client.get_embedding_size(EMBED_MODEL),
            distance=models.Distance.COSINE,
        ),
    )
    client.upload_collection(
        "notes",
        vectors=[models.Document(text=c["text"], model=EMBED_MODEL) for c in chunks],
        payload=chunks,
        ids=list(range(len(chunks))),
    )
    print(f"Indexed {len(chunks)} pieces from notes.pdf")
    return client


def research_both(state: VerifyState):
    """Find matching notes for each sub-question, then search the web."""
    client = build_index()
    found = {}
    for sub in state["plan"]:
        hits = client.query_points(
            "notes", query=models.Document(text=sub, model=EMBED_MODEL), limit=2
        ).points
        for hit in hits:
            found[hit.payload["url"]] = hit.payload
    return research({**state, "sources": list(found.values())})


graph = StateGraph(VerifyState)
for name, node in [("plan", plan), ("research", research_both), ("reflect", reflect),
                   ("search", search), ("write", write), ("verify", verify)]:
    graph.add_node(name, node)
graph.add_edge(START, "plan")
graph.add_edge("plan", "research")
graph.add_edge("research", "reflect")
graph.add_conditional_edges("reflect", route, {"search": "search", "answer": "write"})
graph.add_edge("search", "reflect")
graph.add_edge("write", "verify")
graph.add_edge("verify", END)
app = graph.compile()


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    result = app.invoke(
        {"question": question, "query": "", "queries": [], "sources": [], "tokens": 0,
         "answer": "", "plan": [], "claims": [], "verified": []},
        {"recursion_limit": 15},
    )
    text = report(result)
    with open("report.md", "w", encoding="utf-8") as f:
        f.write(text)
    print("\n" + text)
    from_notes = sum(
        result["sources"][c["source"] - 1]["url"].startswith("notes.pdf")
        for c in result["verified"]
    )
    print(f"\nClaims written: {len(result['claims'])}, passed: {len(result['verified'])}")
    print(f"From your notes: {from_notes}\nTokens: {result['tokens']}")