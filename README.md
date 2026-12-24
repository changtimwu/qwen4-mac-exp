# qwen4-mac-exp

Experiments running **Qwen 4** (`Qwen4-35B-A3B`, 4-bit) locally on Apple Silicon Macs with the [Splash](https://github.com/incoai/splash) inference engine. The work reproduces, and then extends, the tests from [a YouTube video](https://www.youtube.com/watch?v=ayxQ_vkuUqM) that runs this model on a 16 GB Mac mini.

> [!WARNING]
> **Splash is not a general-purpose GGUF runner, and it does not replace llama.cpp.**
> Splash reads GGUF (and MLX) files, but it only serves a fixed list of model families. Each family needs a DFlash2 draft model trained for it and Metal kernels written for its shapes. It identifies the family from the model's own configuration and GGUF headers, not from the repository name. Any other architecture is refused before the weights download, with `no DFlash2 draft is known for the <name> family`.
>
> Families supported in Splash 1.9.1 (`install/families.py`):
> - Qwen3.8-27B
> - Qwen3.6-35B-A3B
> - Qwen3.5-122B-A10B (including the Ornith-1.5-122B fine-tune)
> - Qwen3.8-Flash-Next
> - Qwen4-35B-A3B
> - Flint
> - Inkling-2-Mini
> - Muse-Glimmer-1.5-30B
>
> To list the families your install supports, run the command below. It prints JSON keyed by family name, with the options each family can use.
>
> ```sh
> P=$(brew --prefix incoai/tap/splash)/libexec
> $P/python/bin/python3 $P/install/families.py | python3 -c 'import json,sys; print("\n".join(json.load(sys.stdin)))'
> ```
>
> For any other model, use llama.cpp, LM Studio, Ollama or MLX instead.

## Results at a glance

These results come from an Apple M6 with 32 GB of RAM, running macOS 27.0.1, with model `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` and DFlash2 speculative decoding. The test asks the model to retrieve 3 codes and 24 records from a long document. A file passes ("golden") only with every record in order, all codes, and at least 40 tok/s.

The profiles:
- **A (video):** the video's flags, with expert memory capped at 5800M (40K) or 5400M (100K). Most experts stream from the SSD.
- **B (auto):** the same flags with automatic expert memory, so all 16.6 GB of experts stay in RAM.

**40K tokens** ([details](benchmarks/40k/README.md)):

| Splash | Profile | Median tok/s | First text | Records /72 | Golden |
|---|---|---:|---:|---:|---:|
| 1.8.2 (video, 16 GB Mac mini) | A | 53.88 | 32.5 s | 72 | 3/3 |
| 1.8.2 | A | 53.64 | 28.8 s | **72** | **3/3** |
| 1.8.2 | B | 173.24 | 27.5 s | 63 | 2/3 |
| 1.9.1 | A | 55.92 | 22.7 s | 61 | 1/3 |
| 1.9.1 | B | **178.65** | **19.9 s** | 61 | 1/3 |

**100K tokens** ([details](benchmarks/100k/README.md)). The video didn't publish its 100K prompts, so these runs use approximate prompts built from its 40K ones:

| Splash | Profile | Median tok/s | First text | Records /72 | Golden |
|---|---|---:|---:|---:|---:|
| 1.8.2 (video, its own prompts) | A | 43.36 | 80.0 s | 72 | 3/3 |
| 1.8.2 | A | 46.34 | ~77 s | 69 | 2/3 |
| 1.8.2 | B | 165.51 | ~71.5 s | 69 | 2/3 |
| 1.9.1 | B | **170.57** | **~52 s** | 69 | 2/3 |

Key findings:
- **The video reproduces exactly on Splash 1.8.2.** With the same flags, all three 40K answers are byte-identical to the video's, at the same speed.
- **32 GB is about 3.2–3.5× faster.** All experts fit in RAM, so generation runs at about 165–180 tok/s against about 45–55 tok/s with the video's 16 GB-sized cap.
- **Accuracy on these prompts depends on small differences.** Every failure is one record skipped or added, which shifts the rows after it. Results change between Splash 1.8.2 and 1.9.1, and between streamed and resident experts. 1.9.1's output also changes between server starts: file 7 failed once and passed twice. So treat single 1.9.1 runs as samples, not fixed results.
- **1.9.1 reads long prompts faster.** At 100K tokens, the first text arrives after about 52 s, against about 71.5 s on 1.8.2.

## Memory usage

These measurements use Splash 1.9.1 with profile B (all experts in RAM) and a 100K context, on a 32 GB M6. "Wired" memory is locked in RAM and can't be compressed or swapped. It comes from `vm_stat`, sampled every second during a 100K-token request.

| State | Wired memory |
|---|---:|
| Baseline, no Splash running | 2.5 GiB |
| Splash loaded, idle | 22.2 GiB |
| **Peak during a 100K-token request** | **23.0 GiB** |
| Left for macOS, apps and other models | **~9 GiB** |

At peak, Splash itself takes about 20.5 GiB. It sizes itself to a budget from Metal: the GPU working set macOS recommends on this Mac (24.96 GiB), minus a 1 GiB margin, gives a 23.96 GiB hard budget. Splash's own plan, from `GET /status` → `memory_plan.budget`:

| Part | Size |
|---|---:|
| Model weights (all experts resident) | 18.53 GiB |
| Prefill work buffers | 0.60 GiB |
| Runtime overhead reserve | 0.50 GiB |
| DFlash2 draft weights | 0.38 GiB |
| Pipeline reserve | 0.25 GiB |
| Recurrent state, PLE row cache | 0.16 GiB |
| Fixed runtime, as Splash reports it (`fixed_runtime_bytes`) | 20.35 GiB |
| KV cache capacity (NVFP4, the rest of the budget) | 3.44 GiB |

The parts above add up to slightly more than Splash's own fixed figure. Splash doesn't say how it combines them.

**Running other models next to it:** the ~9 GiB left over is shared with macOS and your apps, which realistically leaves about 4–6 GiB.
- **Small speech models probably fit**, for example Qwen3-ASR-0.6B, Whisper large-v3-turbo or Kokoro TTS. Running them on the CPU or Neural Engine avoids competing with Splash for the GPU.
- **A second large LLM won't fit.**
- **If you need more room**, cap Splash with `--expert-memory`, for example `12G`. Speed then falls somewhere between 54 and 175 tok/s, not yet measured.

**Tested with Qwen3-ASR-0.6B** ([details](benchmarks/cohost/README.md)). Both ran together with no errors, but they compete for the GPU:

| | Alone | Both busy |
|---|---:|---:|
| Splash generation (40K) | 177 tok/s | 147 tok/s (−17%) |
| ASR, 55 s clip | 2.3 s | 9.1 s (about 4× slower) |
| Peak wired memory | 23.0 GiB (Splash) | 25.6 GiB, with compression and 1.1 GB of swap |

On Torch MPS, ASR took ~3.3 GiB.

**ASR on the Neural Engine** ([details](benchmarks/cohost/README.md#asr-on-the-neural-engine-2026-12-23-follow-up-to-issue-1)). These rows use a fixed pace of one 28 s clip every 7 s, so each setup handles the same amount of audio:

| ASR | Splash tok/s | ASR latency (28 s clip), alone → under load | ASR memory |
|---|---:|---:|---:|
| Qwen3-ASR on the GPU (MPS) | −8% | 1.04 s → 4.04 s | ~3.3 GiB wired |
| Qwen3-ASR on the Neural Engine (speech-swift, Core ML) | −10% | 2.58 s → 2.95 s | ~0 wired, 413 MB |
| Parakeet TDT v3 on the Neural Engine | −1% | 0.08 s → 0.15 s | (same process) |

The Neural Engine keeps ASR fast under load and saves ~3 GiB, but it doesn't spare Splash: shared memory bandwidth, CPU and power still slow Splash about as much as the GPU version did. The Neural Engine build of Qwen3-ASR only accepts clips up to 30 s. Parakeet is the lightest option but doesn't support Chinese.

## Vision (image input)

Qwen4-35B-A3B is a vision-language model, and Splash accepts base64 images for it in the OpenAI format (`image_url` with a `data:image/...;base64,` URL). The video's `--language-only` flag turns vision off. To turn it on, start Splash without that flag. The first start also needs to leave out `--offline`, to download the 903 MB vision encoder.

**Tested** ([details](benchmarks/vision/README.md)): an 800×500 test image with an invoice number, a total and three shapes was read fully correctly in 0.85 s. Vision added 0.84 GiB of weights (idle wired memory went from 22.2 to 23.3 GiB). All experts still fit in RAM, but the room for the KV cache shrank from 3.44 to 2.77 GiB. Splash refuses video for Qwen4.

**Real receipt photos** (20 phone photos from the public CORD dataset): 182 of 188 fields were read correctly (97%) after checking each miss by eye, in 1–2.6 s per photo, or about 9–10 s for 2304×4096 photos. The real errors were 2 misread digits on very faded printing, a wrapped item line read wrongly, one tax put under "discount" and one dropped prefix.

**Chinese document photos** (16 phone photos of 8 page types from Real5-OmniDocBench, curled paper and uneven light): 97.7% mean character accuracy. A handwritten note, books, magazines, exam papers and textbooks scored 96–100%. A dense multi-column newspaper page was the weak spot (85–94%). About 10–16 s per page.

The model card publishes only two vision scores: Chartography 27.8 and VideoIndex 52.9. There are none for MMMU, DocVQA or OCRBench.

## Capacity: live ASR → LLM sessions

How many live Chinese **speech recognition → LLM rephrase** sessions can run at once, with the rephrased text ready within 5 s of each pause? ([details](benchmarks/capacity/README.md), [issue #2](https://github.com/changtimwu/qwen4-mac-exp/issues/2))

| ASR setup (Qwen3-ASR-0.6B) | Sessions meeting the 5 s target |
|---|---:|
| Neural Engine, 1 speech-server | **8** (~7 allowing for pause detection) |
| Neural Engine, 2 speech-servers | **12** (~11) |
| Neural Engine, 3 speech-servers | no better than 2 |
| **GPU, 1 sglang-omni server** | **14** (including pause detection) |
| GPU, 2 sglang-omni servers | worse: 16 sessions fail |

ASR is the bottleneck: each server handles one sentence at a time, and the Neural Engine fills up at about 12 sessions. The rephrase on Splash (8 requests at once) took only 0.5–1.1 s (p95), except with two GPU ASR servers, which slowed it badly. On the same sentences, the character error rate was 4.9% on the GPU and 5.6% on the Neural Engine. These are short rephrases; longer LLM outputs weren't tested.

## NVFP4 KV cache in software

The video's flags include `--kv-format nvfp4`. This stores the attention KV cache (the model's memory of the prompt) in **NVFP4**, NVIDIA's 4-bit floating-point format:
- each value is a 4-bit float (E2M1: 1 sign bit, 2 exponent bits, 1 mantissa bit);
- each block of 16 values shares one 8-bit FP8 (E4M3) scale.

Splash's engine names this layout `e2m1_e4m3_scale_per_16`. That works out to about 4.5 bits per value, against 8+ bits for Splash's default `int8` cache and 16 bits for `bf16`. So a 100K-token context fits in about 3.4 GiB.

NVIDIA's Blackwell GPUs compute NVFP4 directly in hardware. Metal has no FP4 or FP8 number types (its smallest floats are `half` and `bfloat`), so Splash **does it in software**: its Metal kernels pack each new key and value into 4-bit codes with their block scales, then unpack and rescale them on the fly during attention. Splash's help text says Qwen4-35B-A3B was trained with this 4-bit KV format, and it offers `nvfp4` for that model only. Using it therefore matches how the model was trained, rather than adding a new loss of precision, while roughly halving the cache size against `int8`.

## Setup

Install Splash with Homebrew:

```sh
brew install incoai/tap/splash
splash --version   # 1.9.1 at the time of writing
```

Splash has no separate download command. The first `splash serve` downloads the model and its matching DFlash2 draft into `~/.cache/huggingface/hub/`:

| Download | Size |
|---|---|
| `unsloth/Qwen4-35B-A3B-GGUF` (UD-IQ4_XS, 2 split files) | ~30 GB |
| `incoai/Qwen4-35B-A3B-DFlash2` (draft) | ~754 MB |

```sh
# First run: downloads, then serves
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS --language-only

# Later runs: use the cached files without contacting the Hub
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS --language-only --offline
```

The server listens on `http://127.0.0.1:8000` by default; change it with `--port`. It serves a chat page, plus OpenAI-compatible and Anthropic Messages APIs. It frees its memory after 10 minutes without a request (`--idle-release`) and reloads on the next request.

Quick test:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
       "messages":[{"role":"user","content":"Say hello in one short sentence."}],
       "max_tokens":40}'
```

### Serving profiles

The video's tuned flags (see its [Splash deep dive](https://github.com/Barty-Bart/local-ai-resources/blob/main/youtube/2026-12-20-qwen-4-16gb-mac-mini/SPLASH-DEEP-DIVE.md)):

```sh
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS --offline \
  --language-only --max-concurrent-requests 1 --reasoning-effort none \
  --kv-format nvfp4 --state-format bf16 --ple-memory 64M --max-cache-disk 0 \
  --max-context 43K --expert-memory 5800M      # 40K profile (16 GB Mac)
# or --max-context 102400 --expert-memory 5400M # 100K profile (16 GB Mac)
```

On a 32 GB Mac, leave out `--expert-memory`, so that all experts load into RAM. This was 3.2–3.5× faster in every test here.

### Running Splash 1.8.2 (the video's version)

The Homebrew tap only installs the latest version. To run 1.8.2 alongside it, download the release tarball named in the tap's 1.8.2 formula, check it, and run its launcher:

```sh
mkdir -p ~/opt/splash-1.8.2 && cd ~/opt/splash-1.8.2
curl -LO https://github.com/incoai/splash/releases/download/1.8.2/splash-1.8.2-arm64-macos26.tar.gz
echo "8c4c9fa83cec4aebeaea3a4e2a2d393b8c47b720511ccd51a563008aac50ecbd  splash-1.8.2-arm64-macos26.tar.gz" | shasum -a 256 -c -
tar -xzf splash-1.8.2-arm64-macos26.tar.gz
L=$PWD/splash-1.8.2-arm64-macos26
PYTHONDONTWRITEBYTECODE=1 $L/python/bin/python3 -s -u $L/install/launcher.py --version   # Splash 1.8.2
```

Both versions share the same downloaded model files.

## Repository layout

```
benchmarks/
  40k/       run.py (benchmark runner and grader), results, README
  100k/      build.py (pads the 40K prompts to ~100K tokens), results, README
  cohost/    Splash + ASR (GPU and Neural Engine) running together: results, scripts, README
  vision/    base64 image tests: synthetic image, receipt photos, Chinese document photos; results, README
  capacity/  live ASR → LLM rephrase sessions: simulator, results, README
```

The prompts come from the reference repo and aren't copied here. Each benchmark README explains how to fetch them, or how to rebuild them.

## Local environment

| Machine | Chip | RAM | macOS | Splash | Status |
|---|---|---|---|---|---|
| Mac #1 | Apple M6 (12-core GPU) | 32 GB | 27.0.1 | 1.9.1 (Homebrew), 1.8.2 (tarball) | 40K and 100K benchmarks run; memory measured |

## Next steps

- Add voice-activity detection (pause cutting) in front of Neural Engine Qwen3-ASR, and test it with a real microphone stream.
- Test vision on tables and multi-page documents, and check whether 100K context still fits with vision on.
- Capacity: test longer LLM outputs (summaries), and real conversation audio.
- Measure the speed of capped expert memory (for example `--expert-memory 12G`) on 32 GB.
- Repeat the runs to separate engine differences from run-to-run luck.
- Compare other engines (Sushi, llama.cpp, MLX).

## References

- Video: [Local AI on a 16GB Mac Mini… This Feels Different (Qwen 4)](https://www.youtube.com/watch?v=ayxQ_vkuUqM)
- Resources: [Barty-Bart/local-ai-resources: 2026-12-20-qwen-4-16gb-mac-mini](https://github.com/Barty-Bart/local-ai-resources/tree/main/youtube/2026-12-20-qwen-4-16gb-mac-mini)
- [Splash](https://github.com/incoai/splash) and its [Homebrew tap](https://github.com/incoai/homebrew-tap)
- Model: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
