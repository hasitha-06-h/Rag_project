"""Run once from your project folder. Makes verifier.py retry and explain empty replies."""
from pathlib import Path

path = Path("verifier.py")
code = path.read_text(encoding="utf-8")

old_call = '    out = structured.with_retry(stop_after_attempt=3).invoke(prompt)\n    used = (out["raw"].usage_metadata or {}).get("total_tokens", 0)\n    return out["parsed"], state["tokens"] + used\n'
new_call = '''    tokens = state["tokens"]
    for attempt in range(3):
        out = structured.with_retry(stop_after_attempt=3).invoke(prompt)
        tokens += (out["raw"].usage_metadata or {}).get("total_tokens", 0)
        if out["parsed"] is not None:
            break
        print("BAD REPLY:", str(out["parsing_error"])[:300])
        print("FINISH REASON:", out["raw"].response_metadata.get("finish_reason"))
        if attempt < 2:
            print("Waiting 60s, then trying again...")
            time.sleep(60)
    return out["parsed"], tokens
'''

if old_call in code:
    code = code.replace(old_call, new_call)
    marker = '    claims = [c.model_dump() for c in parsed.claims[:8]] if parsed else []\n'
    code = code.replace(marker, marker + '    print("WRITER MADE:", len(claims), "claims; source numbers:", [c["source"] for c in claims])\n')
    path.write_text(code, encoding="utf-8")
    print("Fixed: verifier.py")
else:
    print("Nothing changed. Send this message in the chat.")