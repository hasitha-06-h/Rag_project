"""Correct the expected page numbers, then rescore saved results (no API calls)."""
import json
import re
from pathlib import Path

test = Path("evaluate.py")
code = test.read_text(encoding="utf-8")
code = re.sub(r"BIOMASS, CONVERT, DIGEST = .*",
              "BIOMASS, CONVERT, DIGEST = [1, 2, 3], [4, 5, 6, 7, 8, 9], [10, 11]", code)
code = re.sub(r"HYDRO, GEO = .*",
              "HYDRO, GEO = list(range(11, 21)), list(range(21, 28))", code)
test.write_text(code, encoding="utf-8")

from evaluate import TESTS, summary

pages_for = {question: pages for question, _, pages in TESTS}
for name in ["results.json", "agentic_results.json"]:
    path = Path(name)
    if not path.exists():
        continue
    results = json.loads(path.read_text(encoding="utf-8"))
    for r in results:
        r["retrieval_hit"] = bool(set(r["retrieved_pages"]) & set(pages_for[r["question"]]))
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=====", name, "=====")
    summary(results)