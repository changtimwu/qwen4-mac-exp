"""Fetch Mandarin test sentences from FLEURS (google/fleurs, cmn_hans_cn, CC-BY-4.0) as 16 kHz
16-bit WAV files, and write segments.json for sim.py.

Usage: python3 prepare_fleurs.py OUT_DIR [COUNT]   (default 60 clips; streams the 525 MB archive
and stops after COUNT clips; needs macOS afconvert)
"""
import json, os, subprocess, sys, tarfile, urllib.request, wave

out = os.path.abspath(sys.argv[1])
count = int(sys.argv[2]) if len(sys.argv) > 2 else 60
base = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/cmn_hans_cn/"
os.makedirs(os.path.join(out, "raw"), exist_ok=True)
os.makedirs(os.path.join(out, "wav"), exist_ok=True)

text = {}
for line in urllib.request.urlopen(base + "test.tsv").read().decode("utf-8").splitlines():
    cols = line.split("\t")
    text[cols[1]] = cols[2]

n = 0
with tarfile.open(fileobj=urllib.request.urlopen(base + "audio/test.tar.gz"), mode="r|gz") as t:
    for m in t:
        if m.isfile() and m.name.endswith(".wav"):
            name = os.path.basename(m.name)
            open(os.path.join(out, "raw", name), "wb").write(t.extractfile(m).read())
            n += 1
            if n >= count:
                break

segs = []
for name in sorted(os.listdir(os.path.join(out, "raw"))):
    dst = os.path.join(out, "wav", name)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
                    os.path.join(out, "raw", name), dst], check=True)
    w = wave.open(dst)
    segs.append({"wav": dst, "seconds": round(w.getnframes() / w.getframerate(), 2), "text": text.get(name)})
json.dump(segs, open(os.path.join(out, "segments.json"), "w"), ensure_ascii=False, indent=0)
print(len(segs), "clips,", min(s["seconds"] for s in segs), "-", max(s["seconds"] for s in segs), "s")
