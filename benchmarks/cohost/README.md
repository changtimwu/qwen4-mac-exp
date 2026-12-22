# Co-hosting: Splash LLM + Qwen3-ASR

Can a speech recognizer run next to Qwen4-35B-A3B on a 32 GB Mac? This test runs both servers together and measures memory, speed and errors.

## Setup (2026-12-23, Apple M6, 32 GB, macOS 27.0.1)

| | LLM | ASR |
|---|---|---|
| Server | Splash 1.9.1, port 8000 | sglang-omni ([changtimwu/sglang-omni-exp](https://github.com/changtimwu/sglang-omni-exp) `experiments/run_qwen3_asr.sh`), port 8001 |
| Model | Qwen4-35B-A3B UD-IQ4_XS, all experts in RAM | Qwen3-ASR-0.6B |
| Device | GPU (Metal) | GPU (Torch MPS) |
| Flags | video's tuned flags, `--max-context 43K`, `--idle-release off`, no `--expert-memory` | `--asr.engine.max_running_requests 1` |
| Workload | 40K retrieval test, files 7–9 ([../40k](../40k/README.md)) | a 55 s clip transcribed in a loop |

The ASR server was started first, then Splash.

## Results

**Memory** (wired = locked in RAM; from `vm_stat`):

| State | Wired | Notes |
|---|---:|---|
| Nothing running | 2.5 GiB | |
| ASR alone, loaded | 5.8 GiB | ASR takes ~3.3 GiB, much more than its 0.6B weights |
| ASR + Splash, idle | 22.4 GiB | Splash printed `Waiting for sufficient available memory to start`, then `growth paused`. macOS compressed 5.3 GiB and swap use rose to 1.1 GB. |
| **Both busy (peak)** | **25.6 GiB** | Peak compressed memory 2.4 GiB; swap stayed at 1.1 GB |

Splash's plan didn't shrink to make room for ASR: it kept the same 23.96 GiB budget. Instead, macOS compressed and swapped other memory, mostly ASR's and the apps'.

**Speed:**

| | Alone | Both busy | Change |
|---|---:|---:|---:|
| Splash generation (median, 40K) | 177.35 tok/s | 146.97 tok/s | **−17%** |
| Splash first text (40K prompt) | 19.7 s | 22.7 s | +15% |
| ASR, 55 s clip | 2.3 s | 9.1 s median (2.6–11.1 s) | **about 4× slower** |
| ASR, 13 s clip | 0.5 s | — | |

**Errors:** none. All 11 ASR requests made during the Splash run returned 200. Splash's accuracy matched the run with ASR idle (63/72 in both runs).

## Takeaways

- **It works.** Qwen3-ASR-0.6B and Qwen4-35B-A3B (all experts resident) run together on 32 GB with no failures. Even under load, ASR stays about 6× faster than real time.
- **The GPU is the contended resource.** Both servers use Metal, so ASR slows about 4× while Splash generates, and Splash loses about 17%. Moving ASR off the GPU, onto the Neural Engine or CPU, should remove most of that contention. See the ANE survey issue.
- **Memory is tight but holds.** At peak, 25.6 GiB is wired, and macOS has to compress memory and use swap. For a bigger margin, cap Splash with `--expert-memory`, at some cost in speed.
- **ASR uses more memory than expected:** ~3.3 GiB for a 0.6B model on Torch MPS. A Core ML or ANE build would likely be much smaller.

## Files

- `results/cohost-asr-idle.csv`: Splash 40K run with ASR loaded but idle.
- `results/cohost-asr-busy.csv`: Splash 40K run with ASR transcribing continuously.
- `results/asr-latency-during-splash.txt`: HTTP status and latency of each ASR request during that run.

---

## ASR on the Neural Engine (2026-12-23, follow-up to [issue #1](https://github.com/changtimwu/qwen4-mac-exp/issues/1))

This repeats the test with ASR on the Apple Neural Engine instead of the GPU, using [speech-swift](https://github.com/soniqo/speech-swift)'s server (`brew install speech`, version 0.0.30). It also tests Parakeet as an alternative model.

| ASR setup | Server | Runs on |
|---|---|---|
| **GPU Qwen3** (baseline) | sglang-omni, Qwen3-ASR-0.6B, Torch MPS | GPU |
| **ANE Qwen3** | `SPEECH_COREML_COMPUTE_UNITS=ane speech-server`, model `qwen3-coreml` (Qwen3-ASR-0.6B, full Core ML INT8) | Neural Engine + CPU |
| **Parakeet** | same server, model `parakeet` (Parakeet TDT v3, Core ML INT8) | Neural Engine + CPU |

`SPEECH_COREML_COMPUTE_UNITS=ane` loads every Core ML model as `.cpuAndNeuralEngine`, which leaves the GPU out entirely. Without it, the Qwen3 encoder defaults to `.all`, which can use the GPU.

### ASR alone

All three were tested on a 28 s clip and the 13 s `hello` clip, each request looped for 20 s. GPU utilization is from `ioreg` (`Device Utilization %`).

| | 28 s clip | 13 s clip | GPU use | Memory |
|---|---:|---:|---:|---:|
| GPU Qwen3 | **1.04 s** | 0.5 s | 79% | ~3.3 GiB wired |
| ANE Qwen3 | 2.58 s | 0.99 s | **0%** | **~0 wired; 413 MB process (both Core ML models loaded)** |
| Parakeet | **0.08 s** | 0.07 s | **0%** | (same process as ANE Qwen3) |

Both Neural Engine setups left the GPU at 0%, so placement is confirmed. On its own, ANE Qwen3 is about 2.5× slower than the GPU version.

**Limits:**
- **ANE Qwen3 rejects audio over 30 s.** Its encoder has a fixed 3,000-frame input (`Audio too long: 5500 mel frames exceeds fixed shape 3000`), so longer audio must be split into ≤30 s pieces first, for example with voice-activity detection.
- **Parakeet doesn't know Chinese.** The test clip speaks its numbers in Chinese (一 二 三 四 五). Both Qwen3 setups transcribed them correctly, but Parakeet gave "E R zen z O". Parakeet covers English plus 24 other European languages.
- **ANE Qwen3 is slightly less accurate on English:** "vocoders" became "vocabularies", and "SGLang Omni" became "SG Language".
- The first request to each Core ML model takes 40–65 s while it's compiled for the Neural Engine. Later requests reuse the compiled model.

### Running alongside Splash

Splash 1.9.1 with all experts in RAM ran the 40K test while ASR transcribed the 28 s clip. Each Splash result is the median of 3 files. Splash alone ran at 179.17 and 177.33 tok/s, with the first text after ~19.7–21.3 s.

**At a steady 4× real time (one 28 s clip every 7 s):** this is a fair comparison, because every setup processes the same amount of audio.

| ASR | Splash tok/s | vs alone | Splash first text | ASR latency (alone) | Peak wired |
|---|---:|---:|---:|---:|---:|
| none | 177–179 | — | 19.7–21.3 s | — | 22.6–22.8 GiB |
| GPU Qwen3 | 164.29 | −8% | 21.3–22.9 s | 4.04 s (1.04 s): **3.9× slower** | 25.7 GiB, swap +0.9 GB |
| ANE Qwen3 | 160.39 | −10% | 21.3–22.5 s | 2.95 s (2.58 s): +14% | 25.1 GiB |
| Parakeet | **176.09** | **−1%** | 20.3–21.4 s | 0.15 s (0.08 s) | 24.9 GiB |

**Back to back, as fast as possible:** each setup processed a different amount of audio, so this is not a fair comparison.

| ASR | 28 s clips processed | Splash tok/s | ASR latency |
|---|---:|---:|---:|
| GPU Qwen3 | 22 | 150.91 (−16%) | 4.15 s |
| ANE Qwen3 | 29 | 132.13 (−26%) | 2.96 s |
| Parakeet | 748 (~250× real time) | 122.84 (−31%) | 0.11 s |

### What this shows

- **Moving ASR to the Neural Engine protects ASR, not Splash.**
  - Under load, ANE Qwen3 keeps its latency (+14%), while the GPU version slows 3.9×. So under contention, ANE Qwen3 is faster than the GPU version (2.95 s against 4.04 s), even though it's slower on its own.
  - Splash still slows by about the same amount at an equal pace (−10% against −8%).
- **The Neural Engine isn't fully independent of the GPU.** Even with the GPU at 0% for ASR, Neural Engine work slowed Splash, both its generation and its first text. The likely causes are the shared memory bandwidth (Splash's generation is bandwidth-bound), the shared CPU, and the chip's power budget. This is an inference: the cause wasn't measured directly.
- **The cost to Splash scales with how much work ASR does, not with where it runs.** Parakeet does very little work per second of audio, so at 4× real time Splash barely notices it (−1%). Running flat out at ~250× real time, it slows Splash more than the others.
- **Memory improves a lot:** ~0 wired and a 413 MB process, against ~3.3 GiB wired for the GPU version. Peak wired fell by 0.6–0.8 GiB, and swap stopped growing.

**Recommendation:**
- **Multilingual or Chinese audio:** use ANE Qwen3 (`speech-server`, `qwen3-coreml`). Expect ASR latency that stays steady under load, much less memory, and about the same cost to Splash as the GPU version. Split audio into pieces of 30 s or less.
- **English or European audio only:** use Parakeet on the Neural Engine. It's much faster, and at realistic loads it costs Splash almost nothing.

Scripts are in `scripts/`:
- `asrload.sh` loops or paces ASR requests and samples GPU utilization.
- `cohost.sh` runs Splash's 40K test with an optional ASR load and tracks peak wired memory.
