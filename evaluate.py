"""Step 6: score the agent on 20 questions about notes.pdf (notes only, no web)."""
import csv
import json
import sys
import time
from pathlib import Path

from pydantic import BaseModel, Field
from qdrant_client import models

from rag import EMBED_MODEL, build_index
from verifier import ask, verify, write

BIOMASS, CONVERT, DIGEST = [1, 2, 3], [4, 5, 6, 7, 8, 9], [10, 11]
HYDRO, GEO = list(range(11, 21)), list(range(21, 28))
NONE = "NOT IN NOTES"

# (question, expected answer, PDF pages that contain it)
TESTS = [
    ("What is biomass energy and why is it important?",
     "Organic matter from land and water plants; renewable, plants regrow, stores solar energy, "
     "can become solid, liquid and gas fuels, can generate electricity.", BIOMASS),
    ("Explain the different biomass conversion technologies.",
     "Anaerobic digestion, fermentation, chemical reduction, pyrolysis, liquefaction, "
     "gasification, steam gasification, hydrogenation.", CONVERT),
    ("What factors affect biodigestion?",
     "pH, temperature, total solids, loading rate, seeding, uniform feeding, C/N ratio, "
     "diameter to depth ratio, nutrients, mixing, retention time, feedstock, toxicity, "
     "pressure, acid accumulation.", DIGEST),
    ("How does a hydroelectric power station work?",
     "Stored water flows through the penstock and turns a turbine that drives a generator; "
     "water leaves through the draft tube and tail race.", HYDRO),
    ("What is geothermal energy and what are its applications?",
     "Heat stored inside the Earth; electricity, industrial heating, space heating, "
     "greenhouses, aquaculture.", GEO),
    ("What are some examples of biomass?",
     "Wood and forest residues, agricultural waste, animal manure, energy crops.", BIOMASS),
    ("What is the optimum pH for biodigestion?", "6.5 to 7.5", DIGEST),
    ("At what temperature are methane bacteria most active?", "35 to 38 degrees C", DIGEST),
    ("What C/N ratio is suitable for biodigestion?", "About 30:1", DIGEST),
    ("What is the retention time for biodigestion?", "30 to 45 days", DIGEST),
    ("What percentage of total solids is ideal for biodigestion?", "8 to 10 percent", DIGEST),
    ("What is anaerobic digestion?",
     "Microorganisms decompose biomass without oxygen and produce biogas.", CONVERT),
    ("What is produced by fermentation using natural yeast?", "Ethanol", CONVERT),
    ("What is pyrolysis and what does it produce?",
     "Heating biomass without air, giving char, liquid and gases.", CONVERT),
    ("What is gasification?",
     "Heating biomass with limited oxygen or air to produce fuel gas.", CONVERT),
    ("What is the job of the penstock and turbine in a hydro plant?",
     "The penstock carries water to the turbine, which rotates and drives the generator.", HYDRO),
    ("Besides electricity, what are hydroelectric projects useful for?",
     "Flood control, irrigation water storage, drinking water storage.", HYDRO),
    ("What is the exact overall efficiency of a particular hydroelectric power station?",
     NONE, []),
    ("What was the total construction cost of a specific geothermal plant in these notes?",
     NONE, []),
    ("Who won the Nobel Prize for inventing the biogas digester?", NONE, []),
]


class Score(BaseModel):
    correctness: float = Field(description="0 wrong or missing, 0.5 partly right, 1 right")
    relevant: bool = Field(description="True if the claims address the question")
    answered: bool = Field(description="True if the claims give the specific thing asked for")


def run_one(client, question, expected, pages):
    start = time.time()
    hits = client.query_points(
        "notes", query=models.Document(text=question, model=EMBED_MODEL), limit=4
    ).points
    state = {"question": question, "sources": [h.payload for h in hits], "tokens": 0}
    state.update(write(state))
    state.update(verify(state))
    answer = "\n".join(c["text"] for c in state["verified"]) or "(no answer)"
    score, tokens = ask(Score, (
        f"Question: {question}\nExpected answer: {expected}\nAgent claims:\n{answer}\n\n"
        "Score the claims against the expected answer."
    ), state)
    found = [int(s["url"].split("page=")[1].split("&")[0]) for s in state["sources"]]
    return {
        "question": question,
        "unanswerable": expected == NONE,
        "retrieved_pages": found,
        "retrieval_hit": bool(set(found) & set(pages)),
        "written": len(state["claims"]),
        "claims": [{"text": c["text"], "page": found[c["source"] - 1]}
                   for c in state["verified"]],
        "correctness": min(max(score.correctness, 0), 1),
        "relevant": score.relevant,
        "answered": score.answered,
        "tokens": tokens,
        "seconds": round(time.time() - start - (60 if state["claims"] else 0)),
    }


def summary(results):
    known = [r for r in results if not r["unanswerable"]]
    unknown = [r for r in results if r["unanswerable"]]

    def percent(values):
        return f"{100 * sum(values) / len(values):.0f}%" if values else "not tested yet"

    written = sum(r["written"] for r in results)
    passed = sum(len(r["claims"]) for r in results)
    print(f"\n--- SCORES ({len(results)} of {len(TESTS)} questions) ---")
    print("Retrieval hit rate:", percent([r["retrieval_hit"] for r in known]))
    print("Correctness:       ", percent([r["correctness"] for r in known]))
    print("Relevance:         ", percent([r["relevant"] for r in known]))
    print("Refusal accuracy:  ", percent([not r["answered"] for r in unknown]))
    print(f"Claims passed:      {passed} of {written}")
    print("Average tokens:    ", sum(r["tokens"] for r in results) // len(results))
    print("Average seconds:   ", sum(r["seconds"] for r in results) // len(results))


if __name__ == "__main__":
    batch = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    out = Path("results.json")
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else []
    done = {r["question"] for r in results}
    client = build_index()
    for question, expected, pages in [t for t in TESTS if t[0] not in done][:batch]:
        print("\nTesting:", question)
        try:
            results.append(run_one(client, question, expected, pages))
        except Exception as error:
            print("STOPPED:", str(error)[:300])
            break
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        time.sleep(30)  # rate limit
    if results:
        summary(results)
        with open("hand_check.csv", "w", newline="", encoding="utf-8-sig") as f:
            sheet = csv.writer(f)
            sheet.writerow(["question", "claim", "pdf_page", "supported? (yes/no)"])
            for r in results:
                sheet.writerows([r["question"], c["text"], c["page"], ""] for c in r["claims"])