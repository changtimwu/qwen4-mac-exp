# 40K retrieval benchmark

This reproduces the reference video's [40K test](https://github.com/Barty-Bart/local-ai-resources/tree/main/youtube/2026-12-20-qwen-4-16gb-mac-mini/benchmark-40k).

Each of three files (7, 8 and 9) is a single user message of about 40.5K tokens. The model must return 3 exact codes and a JSON array of 24 records taken from three numbered ranges (start, middle and end of the document). Settings: temperature 0, at most 1,408 output tokens.

A file counts as a "golden" pass only with all of the following:
- 24/24 records in the right order
- 3/3 codes
- `finish=stop`
- 0 reused prompt tokens
- at least 40 tok/s

## Running

The reference repo publishes the prompts (`files.json`) and a scorer, but not the code that sent the requests. `run.py` sends each prompt the way the reference README describes, and grades the answer with the logic from the reference `replay.py`. It uses only the Python standard library.

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/Barty-Bart/local-ai-resources.git
git -C local-ai-resources sparse-checkout set youtube/2026-12-20-qwen-4-16gb-mac-mini

# Video's 40K profile (A). Leave out --expert-memory for profile B.
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS --offline \
  --language-only --max-concurrent-requests 1 --reasoning-effort none \
  --kv-format nvfp4 --state-format bf16 --ple-memory 64M --max-cache-disk 0 \
  --max-context 43K --expert-memory 5800M

python3 run.py --label my-run \
  --bank local-ai-resources/youtube/2026-12-20-qwen-4-16gb-mac-mini/benchmark-40k/files.json
```

Results go to `results/<label>.csv`, with the raw answers in `results/<label>-answers.json`.

Speed is the streamed generation rate: (output tokens − 1) ÷ seconds after the first text. The video's speed column came from the server instead.

## Results (2026-12-23, Apple M6, 32 GB, macOS 27.0.1, Splash 1.9.1)

| Profile | Expert memory | Median tok/s | First text | Records /72 | Codes /9 | Golden |
|---|---|---:|---:|---:|---:|---:|
| Video (16 GB M6, Splash 1.8.2) | 5800M | 53.88 | 32.5 s | 72 | 9 | 3/3 |
| A: video flags | 5800M (32% of experts in RAM) | **55.92** | 22.7 s | 61 | 9 | 1/3 |
| B: video flags, auto experts | auto (all 16.6 GB in RAM) | **178.65** | 19.9 s | 61 | 9 | 1/3 |

Per file:

| File | A tok/s | B tok/s | Rows | Blocks | Notes |
|---|---:|---:|---:|---|---|
| 7 | 54.16 | 178.27 | 22/24 | 6/8/8 | Added an extra record (Northtown) at row 7 and dropped Ironmere |
| 8 | 56.89 | 178.65 | 24/24 | 8/8/8 | Answer is byte-identical to the video's Splash answer |
| 9 | 55.92 | 184.24 | 15/24 | 8/7/0 | Skipped Springstead (row 16), so every later record is off by one |

### Observations

- **Speed:** with the video's memory cap, this M6 matches the video's 16 GB Mini (about 56 against 54 tok/s). Without the cap, all experts stay in RAM and generation is about 3.2× faster.
- **Accuracy:** answers are byte-identical between A and B, so expert streaming does not change the output. File 8 matches the video exactly. Files 7 and 9 differ, each by one misplaced record. The video ran Splash 1.8.2 and this run used 1.9.1, so the engine version is the likely cause. That is not verified yet.
- **Next step:** run the same profiles on Splash 1.8.2 to confirm the version difference.
