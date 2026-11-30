import json

with open("relatorio/canva_tx_inspect.json", encoding="utf-8") as f:
    d = json.load(f)

print("Transaction ID:", d["transaction"]["transaction_id"])
for idx, p in enumerate(d["design_content"]["pages"], 1):
    bg = p.get("background", {})
    print(f"\n================ SLIDE {idx} (id={p['id']}, bg={bg}) ================")
    for el in p.get("elements", []):
        etype = el.get("type")
        loc = el.get("locator_id")
        pos = f"L={el.get('left',0):.0f}, T={el.get('top',0):.0f}, W={el.get('width',0):.0f}, H={el.get('height',0):.0f}"
        if etype == "text":
            txt = "".join(r.get("characters", "") for r in el.get("textRegions", []))
            fs = el["textRegions"][0]["formatting"].get("fontSize") if el.get("textRegions") else None
            col = el["textRegions"][0]["formatting"].get("color") if el.get("textRegions") else None
            print(f"  [TEXT]  {loc} ({pos}, fs={fs}, col={col}): {repr(txt)}")
        elif "fill" in el and "media" in el.get("fill", {}):
            mid = el["fill"]["media"].get("mediaId")
            print(f"  [IMAGE] {loc} ({pos}, mediaId={mid})")
        else:
            print(f"  [{etype.upper()}] {loc} ({pos})")
