"""Simulate N live sessions of an ASR -> LLM rephrase workflow and measure latency.

Each session "speaks" Mandarin sentences in real time (sleeping for each clip's length,
plus a short pause). When a sentence ends, it is sent to the ASR server; its transcript,
with the session's previous 2 transcripts as context, is then sent to the LLM to rephrase
(streamed). The session keeps speaking while earlier sentences are still being processed.

Latency is measured from the end of a sentence's audio:
  asr  = transcript received
  ttft = first rephrased text
  e2e  = rephrased text complete

Usage:
  python3 sim.py --segments segments.json --sessions 4 --duration 300 --out results/n4.json

segments.json: [{"wav": path, "seconds": float, "text": reference}], clips of 30 s or less.
Only the Python standard library is used.
"""
import argparse, json, random, statistics, subprocess, threading, time, urllib.request, uuid

SYSTEM = ("你是会议记录助手。把用户提供的“当前句”口语转写改写成通顺、简洁的书面中文。"
          "保持原意，不要添加信息，不要解释，只输出改写后的句子。“前文”仅供理解上下文，不要改写前文。")


def asr(url, model, wav):
    boundary = uuid.uuid4().hex
    data = open(wav, "rb").read()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(url + "/v1/audio/transcriptions", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req, timeout=120))["text"]


def rephrase(url, model, context, text, max_tokens):
    user = (("前文：" + " ".join(context) + "\n") if context else "") + "当前句：" + text
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "cache_salt": uuid.uuid4().hex,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    first, out, usage = None, [], {}
    with urllib.request.urlopen(req, timeout=120) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for c in ev.get("choices", []):
                piece = (c.get("delta") or {}).get("content")
                if piece:
                    if first is None:
                        first = time.time()
                    out.append(piece)
    return first, "".join(out), usage


def wired_gib():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split()[0])
    for line in out.splitlines():
        if line.startswith("Pages wired down"):
            return int(line.split(":")[1].strip().rstrip(".")) * page / 2**30
    return 0.0


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))], 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", required=True)
    ap.add_argument("--sessions", type=int, required=True)
    ap.add_argument("--duration", type=float, default=300, help="seconds of speech per session")
    ap.add_argument("--warmup", type=float, default=30, help="ignore sentences ending before this")
    ap.add_argument("--pause", type=float, default=0.6, help="silence between sentences")
    ap.add_argument("--asr-url", default="http://127.0.0.1:8080",
                    help="one URL, or several separated by commas (least busy is used)")
    ap.add_argument("--asr-model", default="qwen3-coreml")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8000")
    ap.add_argument("--llm-model", default="unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--target", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    segs = json.load(open(a.segments))
    asr_urls = a.asr_url.split(",")
    inflight = {u: 0 for u in asr_urls}
    rng = random.Random(a.seed)
    records, lock = [], threading.Lock()
    t0 = time.time()
    stop_sampling = threading.Event()
    peak = {"wired": 0.0}

    def sampler():
        while not stop_sampling.is_set():
            peak["wired"] = max(peak["wired"], wired_gib())
            stop_sampling.wait(2)

    def process(sess, idx, seg, t_end, history):
        rec = {"session": sess, "idx": idx, "wav": seg["wav"].rsplit("/", 1)[-1], "audio_s": seg["seconds"],
               "t_end": round(t_end - t0, 3)}
        try:
            with lock:  # send to the ASR server with the fewest requests in flight
                url = min(asr_urls, key=lambda u: inflight[u])
                inflight[url] += 1
            try:
                text = asr(url, a.asr_model, seg["wav"])
            finally:
                with lock:
                    inflight[url] -= 1
            t_asr = time.time()
            rec["asr"] = round(t_asr - t_end, 3)
            rec["transcript"] = text
            context = [h for h in history[-2:] if h]
            history.append(text)
            first, out, usage = rephrase(a.llm_url, a.llm_model, context, text, a.max_tokens)
            t_done = time.time()
            rec["ttft"] = round((first or t_done) - t_end, 3)
            rec["llm"] = round(t_done - t_asr, 3)
            rec["e2e"] = round(t_done - t_end, 3)
            rec["prompt_tokens"] = usage.get("prompt_tokens")
            rec["completion_tokens"] = usage.get("completion_tokens")
            rec["rephrased"] = out
        except Exception as e:  # recorded as an error, the session keeps going
            history.append(None)
            rec["error"] = repr(e)
        with lock:
            records.append(rec)

    def session(sess):
        order = list(range(len(segs)))
        rng_s = random.Random(a.seed * 1000 + sess)
        rng_s.shuffle(order)
        history, workers = [], []
        time.sleep(rng_s.uniform(0, 8))  # stagger session starts
        k = 0
        while time.time() - t0 < a.duration:
            seg = segs[order[k % len(order)]]
            time.sleep(seg["seconds"])  # speaking
            t_end = time.time()
            w = threading.Thread(target=process, args=(sess, k, seg, t_end, history))
            w.start()
            workers.append(w)
            k += 1
            time.sleep(a.pause)
        for w in workers:
            w.join()

    threading.Thread(target=sampler, daemon=True).start()
    threads = [threading.Thread(target=session, args=(s,)) for s in range(a.sessions)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop_sampling.set()

    used = [r for r in records if r["t_end"] >= a.warmup]
    ok = [r for r in used if "e2e" in r]
    errors = [r for r in used if "error" in r]
    late_third = [r["e2e"] for r in ok if r["t_end"] >= a.warmup + (a.duration - a.warmup) * 2 / 3]
    summary = {
        "sessions": a.sessions, "asr_servers": len(asr_urls), "duration": a.duration, "segments": len(used), "errors": len(errors),
        "e2e_p50": pct([r["e2e"] for r in ok], 50), "e2e_p95": pct([r["e2e"] for r in ok], 95),
        "e2e_max": pct([r["e2e"] for r in ok], 100), "e2e_p95_last_third": pct(late_third, 95),
        "asr_p50": pct([r["asr"] for r in ok], 50), "asr_p95": pct([r["asr"] for r in ok], 95),
        "llm_p50": pct([r["llm"] for r in ok], 50), "llm_p95": pct([r["llm"] for r in ok], 95),
        "ttft_p95": pct([r["ttft"] for r in ok], 95),
        "out_tokens_mean": round(statistics.mean([r["completion_tokens"] or 0 for r in ok]), 1) if ok else None,
        "audio_s_mean": round(statistics.mean([r["audio_s"] for r in used]), 2) if used else None,
        "peak_wired_gib": round(peak["wired"], 2),
    }
    summary["pass"] = bool(ok) and not errors and summary["e2e_p95"] <= a.target and \
        (summary["e2e_p95_last_third"] or 0) <= a.target
    json.dump({"summary": summary, "records": sorted(records, key=lambda r: r["t_end"])},
              open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
