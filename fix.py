"""Run once from your project folder. It repairs agent.py, planner.py and verifier.py."""
import re
from pathlib import Path

for name in ["agent.py", "planner.py", "verifier.py"]:
    path = Path(name)
    if not path.exists():
        print("NOT FOUND:", name)
        continue
    old = path.read_text(encoding="utf-8")

    # 1. Ask for the fixed form strictly, and try up to 3 times.
    new = re.sub(
        r"llm\.with_structured_output\((\w+), include_raw=True\)",
        r'llm.with_structured_output(\1, method="json_schema", include_raw=True)'
        r".with_retry(stop_after_attempt=3)",
        old,
    )

    # 2. Ask the writer for one simple fact per claim.
    if name == "verifier.py" and "ONE short" not in new:
        new = new.replace(
            'that answer the question. "',
            'that answer the question. "\n        "Each claim is ONE short, simple fact '
            'that its source states directly. "',
        )

    if new != old:
        path.write_text(new, encoding="utf-8")
        print("Fixed:", name)
    else:
        print("Already up to date:", name)