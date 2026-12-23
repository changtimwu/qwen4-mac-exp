"""Read CORD receipt photos with a vision model and grade the fields against CORD's ground truth.
Usage: python3 receipts.py ROWS.json IMG_DIR OUT.json [URL]  (rows from the HF datasets-server /rows API)"""
import base64, json, re, sys, time, urllib.request
rows, imgdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
URL = (sys.argv[4] if len(sys.argv) > 4 else "http://127.0.0.1:8000") + "/v1/chat/completions"
PROMPT = ("This is a photo of a receipt. Transcribe it as JSON only, no other text, with keys: "
  '"items" (list of {"name", "qty", "price"} exactly as printed), "subtotal", "discount", "tax", '
  '"total", "cash", "change". Copy numbers exactly as printed, including separators. Use null for anything not on the receipt.')
def digits(s): return re.sub(r"\D", "", str(s or ""))
def norm(s): return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())
def as_list(x): return x if isinstance(x, list) else ([x] if x else [])
results = []
for r in json.load(open(rows))["rows"]:
    i = r["row_idx"]
    try: data = open(f"{imgdir}/cord-test-{i}.jpg", "rb").read()
    except FileNotFoundError: continue
    gt = json.loads(r["row"]["ground_truth"])["gt_parse"]
    body = {"model": "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS", "temperature": 0, "max_tokens": 600,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}},
            {"type": "text", "text": PROMPT}]}]}
    t = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}), timeout=900))
    dt = time.time() - t
    text = d["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text, re.S)
    try: got = json.loads(m.group(0))
    except Exception: got = {}
    checks = []
    gitems, items = as_list(gt.get("menu")), got.get("items") or []
    for k, g in enumerate(gitems):
        p = items[k] if k < len(items) else {}
        checks.append((f"item{k+1}.name", g.get("nm"), p.get("name"), norm(g.get("nm")) == norm(p.get("name"))))
        checks.append((f"item{k+1}.price", g.get("price"), p.get("price"), digits(g.get("price")) == digits(p.get("price"))))
        if g.get("cnt"):
            checks.append((f"item{k+1}.qty", g.get("cnt"), p.get("qty"), digits(g.get("cnt")) == digits(p.get("qty"))))
    st, tt = gt.get("sub_total", {}), gt.get("total", {})
    for name, g, key in [("subtotal", st.get("subtotal_price"), "subtotal"), ("discount", st.get("discount_price"), "discount"),
                         ("tax", st.get("tax_price"), "tax"), ("total", tt.get("total_price"), "total"),
                         ("cash", tt.get("cashprice"), "cash"), ("change", tt.get("changeprice"), "change")]:
        if g: checks.append((name, g, got.get(key), digits(g) == digits(got.get(key))))
    ok = sum(c[3] for c in checks)
    u = d.get("usage", {})
    print(f"cord-test-{i}: {ok}/{len(checks)} fields  {dt:.2f}s  prompt {u.get('prompt_tokens')} out {u.get('completion_tokens')}")
    for c in checks:
        if not c[3]: print(f"   MISS {c[0]}: expected {c[1]!r}, got {c[2]!r}")
    results.append({"row": i, "seconds": round(dt, 2), "usage": u, "score": [ok, len(checks)],
                    "checks": checks, "answer": text})
json.dump(results, open(out, "w"), indent=1, ensure_ascii=False)
tot = [sum(r["score"][0] for r in results), sum(r["score"][1] for r in results)]
print(f"TOTAL {tot[0]}/{tot[1]} fields")
