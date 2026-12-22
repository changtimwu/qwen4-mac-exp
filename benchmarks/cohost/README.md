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
