"""Rescore dococr.py results: turn OmniDocBench's LaTeX circled numbers ($\textcircled{1}$) into
plain digits, drop underscores (fill-in blanks) and whitespace, compare letters and digits only."""
import json, re, sys, unicodedata
def clean(s):
    s = re.sub(r"\$\s*\\textcircled\{(.*?)\}\s*\$", r"\1", s)
    s = unicodedata.normalize("NFKC", s)
    return "".join(c for c in s if unicodedata.category(c)[0] in "LN")
def edit(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
if __name__ == "__main__":
    R = json.load(open(sys.argv[1]))
    for r in R:
        g, p = clean(r["ground_truth"]), clean(r["answer"])
        r["acc_clean"] = round(1 - edit(g, p) / len(g), 4)
        print(f"{r['type']:18} {r['condition']:12} {r['acc_no_punct']:.3f} -> {r['acc_clean']:.3f}")
    print("mean", round(sum(r["acc_clean"] for r in R) / len(R), 4))
    json.dump(R, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
