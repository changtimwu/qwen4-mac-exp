"""Transcribe Chinese document photos (Real5-OmniDocBench) with a vision model and score them
against OmniDocBench's text annotations.
Usage: python3 chinese_docs.py OmniDocBench.json PICK.json IMG_DIR OUT.json [URL]
PICK.json maps a document type to [image_name, chars]; IMG_DIR holds <Condition>__<image_name>."""
import base64, collections, json, os, re, sys, time, unicodedata, urllib.request
gt_path, pick_path, imgdir, out = sys.argv[1:5]
URL = (sys.argv[5] if len(sys.argv) > 5 else "http://127.0.0.1:8000") + "/v1/chat/completions"
PROMPT = ("请将图片中文档的正文文字按阅读顺序原样转写为纯文本。包括标题和正文，忽略页眉、页脚和页码。"
          "不要翻译，不要总结，不要添加任何说明或 Markdown 格式。")
TEXT = {"text_block", "title"}
def gt_text(page):
    dets = [d for d in page["layout_dets"] if d["category_type"] in TEXT and not d.get("ignore")]
    dets.sort(key=lambda d: (d.get("order") is None, d.get("order") or 0))
    return "\n".join(d.get("text", "") for d in dets)
def norm(s, punct=True):
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", "", s)
    if not punct: s = "".join(ch for ch in s if unicodedata.category(ch)[0] in "LN")
    return s
def edit(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
def bag_f1(g, p):
    cg, cp = collections.Counter(g), collections.Counter(p)
    hit = sum((cg & cp).values())
    r, pr = hit / max(len(g), 1), hit / max(len(p), 1)
    return 2 * r * pr / max(r + pr, 1e-9)
pages = {p["page_info"]["image_path"]: p for p in json.load(open(gt_path))}
pick = json.load(open(pick_path))
results = []
for kind, (img, _) in pick.items():
    gt = gt_text(pages[img])
    for cond in ("Warping", "Illumination"):
        path = f"{imgdir}/{cond}__{img}"
        if not os.path.exists(path): continue
        body = {"model": "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS", "temperature": 0, "max_tokens": 8000,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()}},
                    {"type": "text", "text": PROMPT}]}]}
        t = time.time()
        d = json.load(urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}), timeout=1800))
        dt = time.time() - t
        ans = d["choices"][0]["message"]["content"]
        row = {"type": kind, "condition": cond, "image": img, "seconds": round(dt, 2), "usage": d.get("usage"),
               "finish": d["choices"][0].get("finish_reason"), "gt_chars": len(norm(gt))}
        for label, punct in (("acc", True), ("acc_no_punct", False)):
            g, p = norm(gt, punct), norm(ans, punct)
            row[label] = round(1 - edit(g, p) / max(len(g), 1), 4)
        row["char_f1_no_punct"] = round(bag_f1(norm(gt, False), norm(ans, False)), 4)
        row["answer"], row["ground_truth"] = ans, gt
        results.append(row)
        u = d.get("usage") or {}
        print(f"{kind:18} {cond:12} acc {row['acc']:.3f}  no-punct {row['acc_no_punct']:.3f}  char-F1 {row['char_f1_no_punct']:.3f}"
              f"  {dt:6.1f}s  in {u.get('prompt_tokens')} out {u.get('completion_tokens')} {row['finish']}", flush=True)
json.dump(results, open(out, "w"), ensure_ascii=False, indent=1)
for k in ("acc", "acc_no_punct", "char_f1_no_punct"):
    print(k, "mean", round(sum(r[k] for r in results) / len(results), 4))
