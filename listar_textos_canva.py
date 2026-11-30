import json

raw = open(
    r"C:/Users/Usuario/.gemini/antigravity/brain/ed882cdf-9239-4f43-9d3c-ee11aa71685d/.system_generated/steps/469/output.txt",
    encoding="utf-8",
    errors="ignore",
).read().splitlines()[0]
d = json.loads(raw)

for p in d["design_content"]["pages"]:
    print(f"=== {p['id']} ({p.get('title')}) ===")
    for el in p.get("elements", []):
        if el.get("type") == "text":
            txt = "".join(r.get("characters", "") for r in el.get("textRegions", []))
            print(f"  {el['locator_id']} | T={el['top']} L={el['left']} | {txt[:65]!r}")
