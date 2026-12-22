# qwen4-mac-exp

Experiments running **Qwen 4** locally on Apple Silicon Macs.

## Goals

- Get Qwen 4 (starting with `Qwen4-35B-A3B`, 4-bit) running on a Mac.
- Compare inference engines (Splash, Sushi, llama.cpp, MLX, etc.) on throughput, memory use and long-context accuracy.
- Record setups, flags and benchmark results so runs can be reproduced.

## Reference setup (from the video)

The reference video runs the following setup. These are the video's own claims; this repo has not reproduced them yet.

| Item | Value |
|---|---|
| Hardware | Base 16GB Mac mini, 256GB SSD, macOS 27.0 |
| Model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| Quant | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) UD-IQ4_XS (~30 GiB); UD-Q4_K_XL for coding |
| Engine | [Splash](https://github.com/incoai/splash) 1.8.2 with DFlash2 speculative decoding |
| Reported speed | ~54 tok/s @ 40K ctx, ~43 tok/s @ 100K ctx |

Base Splash flags from the reference:

```sh
--language-only --max-concurrent-requests 1 --reasoning-effort none \
--kv-format nvfp4 --state-format bf16 --ple-memory 64M --max-cache-disk 0
```

Per-profile additions:

- 100K context: `--max-context 102400 --expert-memory 5400M`
- 40K context (peak speed): `--max-context 43K --expert-memory 5800M`

## Layout

The repo has no structure yet. A likely layout:

```
engines/      # per-engine setup notes and scripts
benchmarks/   # benchmark scripts and raw results
notes/        # findings and observations
```

## Local environment

_Fill in for each machine tested: chip, RAM, macOS version, free disk._

## References

- Video: [Local AI on a 16GB Mac Mini… This Feels Different (Qwen 4)](https://www.youtube.com/watch?v=ayxQ_vkuUqM)
- Resources: [Barty-Bart/local-ai-resources: 2026-12-20-qwen-4-16gb-mac-mini](https://github.com/Barty-Bart/local-ai-resources/tree/main/youtube/2026-12-20-qwen-4-16gb-mac-mini)
