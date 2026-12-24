# Capacity: live Chinese ASR → LLM rephrase sessions

How many live sessions of a **speech recognition → LLM rephrase** workflow can this Mac run at once? Plan and discussion: [issue #2](https://github.com/changtimwu/qwen4-mac-exp/issues/2).

## Answer (2026-12-23, Apple M6, 32 GB, macOS 27.0.1)

| ASR setup | Sessions that meet the 5 s target |
|---|---:|
| 1 Qwen3-ASR server on the Neural Engine | **8** (plan on ~7 with real pause detection) |
| 2 Qwen3-ASR servers on the Neural Engine | **12** (plan on ~11) |
| 3 servers | no better than 2 |
| **1 Qwen3-ASR server on the GPU** (sglang-omni) | **14**, including pause detection |
| 2 servers on the GPU | worse: 16 sessions fail |

**ASR is the bottleneck, not the LLM.** In every setup except two GPU servers, the rephrase took only 0.5–1.1 s (p95). Speech recognition hit its limit first: one server handles one sentence at a time, and with several servers the Neural Engine itself fills up at about 12 sessions.

## Workload

- **Session:** one live speaker, talking continuously in Mandarin. Each session plays sentences in real time with a 0.6 s pause between them, and each sentence (a segment cut at a pause) is sent as soon as its audio ends. The session keeps talking while earlier sentences are still being processed.
- **Audio:** 60 Mandarin read sentences from [FLEURS](https://huggingface.co/datasets/google/fleurs) (`cmn_hans_cn` test split, CC-BY-4.0), 5–19 s long (median 9.9 s). Each session plays them in its own random order.
- **ASR** (GPU setup [below](#asr-on-the-gpu-sglang-omni)): Qwen3-ASR-0.6B, full Core ML, Neural Engine only (`SPEECH_COREML_COMPUTE_UNITS=ane speech-server`, model `qwen3-coreml`, speech-swift 0.0.30). Accuracy on these sentences: **5.7% character error rate** against the FLEURS references, after removing the English glosses in brackets that the speakers don't say. Some of what's left is number formatting.
- **Rephrase:** Splash 1.9.1, Qwen4-35B-A3B, all experts in RAM, `--language-only --max-concurrent-requests 8 --max-context 16K --reasoning-effort none` plus the video's other flags. The prompt is a short Chinese instruction ("rewrite the current sentence as fluent written Chinese; keep the meaning; add nothing") plus the previous 2 transcripts as context: about 100–200 prompt tokens and about 22 output tokens per sentence.
- **Latency** is measured from the end of a sentence's audio to the end of its rephrased text (streamed).
- **Pass rule:** p95 latency ≤ 5 s over the whole run and over its last third (so the queue isn't still growing), with no errors. Each run lasts 5 minutes; the first 30 s are ignored.

Example (one sentence):
- ASR: 他还参与了许多国家的纸币雕版制作，近期作品包括加拿大新版五元和一百元纸币正面的总理肖像。
- Rephrased: 此外，他还为多个国家设计了纸币雕版，近期作品包括加拿大新版五元和一百元纸币正面的总理肖像。

## Results: ASR on the Neural Engine

**One ASR server:**

| Sessions | Sentences | p50 | **p95** | max | ASR p95 | LLM p95 | Result |
|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 50 | 1.4 s | **2.6 s** | 3.2 s | 2.2 s | 0.5 s | pass |
| 4 | 97 | 1.6 s | **3.3 s** | 4.3 s | 2.9 s | 0.7 s | pass |
| 6 | 150 | 1.8 s | **3.8 s** | 5.3 s | 3.4 s | 0.7 s | pass |
| **8** | 201 | 2.4 s | **4.6 s** | 6.4 s | 4.2 s | 0.7 s | **pass** |
| 9 | 224 | 3.5 s | **6.7 s** | 7.5 s | 6.4 s | 0.7 s | fail |
| 10 | 250 | 13.3 s | **19.3 s** | 20.9 s | 18.8 s | 0.7 s | fail: queue grows |
| 12 | 302 | 35.4 s | **42.5 s** | 44.4 s | 42.0 s | 0.7 s | fail: 39 requests rejected (503) |

**Two ASR servers** (each sentence goes to the less busy one):

| Sessions | Sentences | p50 | **p95** | max | ASR p95 | LLM p95 | Result |
|---:|---:|---:|---:|---:|---:|---:|---|
| 10 | 250 | 1.9 s | **3.5 s** | 5.1 s | 2.9 s | 0.9 s | pass |
| **12** | 302 | 2.5 s | **4.5 s** | 6.7 s | 3.9 s | 1.1 s | **pass** |
| 14 | 352 | 6.9 s | **10.9 s** | 13.4 s | 10.2 s | 1.1 s | fail |
| 16 | 407 | 27.9 s | **50.5 s** | 56.6 s | 49.8 s | 1.0 s | fail |

**Three ASR servers:** 14 sessions still failed, with p95 10.4 s, about the same as with two.

Peak wired memory stayed at 25.0–25.6 GiB in every Neural Engine run.

## What this shows

- **The speech server handles one request at a time.** Four requests sent together finished after 0.8, 1.7, 3.0 and 4.0 s. Each 10–14 s sentence takes about 0.8–1.2 s, so one server is busy about 9% of every second of speech per session. Near 9–10 sessions it's almost always busy, and the queue grows without limit.
- **A second server process runs in parallel** (two requests finished in about 1.1 s each, against 0.95 s for one alone), which raises capacity to 12 sessions. A third adds nothing. The Neural Engine itself (or the CPU work around it) is full at about 12 sessions.
- **The LLM has plenty of room.** Rephrasing short sentences takes about 22 output tokens each. Even 12 sessions keep Splash's 8 lanes far from full: its p95 time rose only from 0.5 s to 1.1 s.
- **Allow for pause detection.** These numbers start the clock when the sentence's audio ends. A real voice-activity detector waits about 0.3–0.8 s of silence before cutting a sentence. Add that to every latency here: 8 sessions on one server (p95 4.6 s) would then be at or just over 5 s, so plan for about 7 per server setup, or 11 with two servers.

## ASR on the GPU (sglang-omni)

The same test with Qwen3-ASR-0.6B served by [sglang-omni](https://github.com/changtimwu/sglang-omni-exp) on the GPU (Torch MPS), which it shares with Splash. The audio, prompt, Splash flags and pass rule are unchanged. Each session count was run once.

**One server:**

| Sessions | Sentences | p50 | **p95** | max | ASR p95 | LLM p95 | Peak wired | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 97 | 1.0 s | **1.8 s** | 2.2 s | 1.5 s | 0.6 s | 25.8 GiB | pass |
| 8 | 201 | 1.1 s | **2.1 s** | 2.9 s | 1.7 s | 0.6 s | 25.9 GiB | pass |
| 12 | 302 | 1.4 s | **2.7 s** | 3.8 s | 2.4 s | 0.6 s | 26.0 GiB | pass |
| **14** | 352 | 1.8 s | **3.7 s** | 4.6 s | 3.3 s | 0.6 s | 26.2 GiB | **pass** |
| 16 | 407 | 6.4 s | **12.2 s** | 14.8 s | 11.9 s | 0.6 s | 25.9 GiB | fail: queue grows |
| 20 | 505 | 47.1 s | **90.0 s** | 93.5 s | 89.6 s | 0.6 s | 25.9 GiB | fail |

**Two servers:**

| Sessions | Sentences | p50 | **p95** | max | ASR p95 | LLM p95 | Peak wired | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 16 | 407 | 6.3 s | **21.5 s** | 25.1 s | 3.9 s | 19.3 s | 28.0 GiB | fail |
| 20 | 505 | 48.8 s | **62.3 s** | 67.0 s | 21.5 s | 46.1 s | 28.2 GiB | fail: 200 requests rejected (503) |

- **One GPU server beats two on the Neural Engine** (14 sessions against 12). An 11 s sentence takes about 0.31 s alone. ASR is still the bottleneck: the server handles one request at a time.
- **ASR on the GPU didn't slow the LLM here.** Rephrase p95 stayed at 0.6 s with one server. The [co-hosting test](../cohost/README.md) did see both slow down, but with 40K-token prompts instead of these 100–200-token ones.
- **Batching isn't available.** sglang-omni refuses it on the Mac GPU: `Qwen3-ASR Torch MPS currently requires max_running_requests=1`.
- **A second server makes it worse.** The LLM step became the slow part. In Splash's log, requests mostly waited behind other requests, and median generation speed fell from about 91 to 43 tok/s. Splash also logged many more memory shortages, and swap use rose from 1.1 to 3.9 GB. Memory pressure and GPU contention could both be responsible; the test doesn't separate them.
- **Accuracy is slightly better:** 4.9% character error rate against 5.6% for the Neural Engine, on the same 176 sentences from the 8-session runs.
- **Pause detection:** adding 0.3–0.8 s to 14 sessions gives a p95 of about 4.0–4.5 s, still within 5 s. There isn't much room beyond that, since 16 sessions fail badly (15 wasn't tested).

## Not tested

- Longer rephrase outputs (for example, summaries), which would load the LLM much more. With ASR on the GPU, they could also slow ASR.
- Real conversation audio with background noise and overlapping speakers.

## Running it

```sh
python3 prepare_fleurs.py ~/fleurs 60          # 60 clips + segments.json

SPEECH_COREML_COMPUTE_UNITS=ane speech-server --port 8080 &   # add more on 8081, 8082...
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS --offline --language-only \
  --max-concurrent-requests 8 --max-context 16K --reasoning-effort none \
  --kv-format nvfp4 --state-format bf16 --ple-memory 64M --max-cache-disk 0 --idle-release off

python3 sim.py --segments ~/fleurs/segments.json --sessions 8 --duration 300 --out results/my-n8.json
# or sweep several counts:
SEGMENTS=~/fleurs/segments.json LABEL=my ./sweep.sh 2 4 6 8 10
ASR=http://127.0.0.1:8080,http://127.0.0.1:8081 SEGMENTS=... LABEL=my2 ./sweep.sh 10 12 14

# ASR on the GPU instead, from a sglang-omni-exp checkout (start it before Splash):
experiments/run_qwen3_asr.sh --port 8001 &
ASR=http://127.0.0.1:8001 ASR_MODEL=Qwen/Qwen3-ASR-0.6B SEGMENTS=... LABEL=mygpu ./sweep.sh 8 12 14 16
```

Warm up each speech server with one request first: its first request compiles the Core ML model for the Neural Engine, which takes about 5–60 s.

Files in `results/`: one JSON per run (`ane-n<N>` = one Neural Engine server, `ane2-` = two, `ane3-` = three; `gpu-` = one GPU server, `gpu2-` = two), each with a summary and every sentence's timings, transcript and rephrased text. `summary.json` collects the summaries.
