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

## Results (2026-12-23, Apple M6, 32 GB, macOS 27.0.1)

Profile A uses the video's exact flags (`--expert-memory 5800M`, which keeps 32% of the experts in RAM). Profile B uses the same flags with automatic expert memory, which on 32 GB keeps all 16.6 GB of experts in RAM.

| Splash | Profile | Median tok/s | First text | Records /72 | Codes /9 | Golden |
|---|---|---:|---:|---:|---:|---:|
| 1.8.2 (video, 16 GB M6) | A | 53.88 | 32.5 s | 72 | 9 | 3/3 |
| **1.8.2** | **A** | **53.64** | 28.8 s | **72** | 9 | **3/3** |
| 1.8.2 | B | 173.24 | 27.5 s | 63 | 9 | 2/3 |
| 1.9.1 | A | 55.92 | 22.7 s | 61 | 9 | 1/3 |
| 1.9.1 | B | **178.65** | 19.9 s | 61 | 9 | 1/3 |

Answers per file. The labels mark byte-identical answers (same SHA-256).

| File | Video | 1.8.2 A | 1.8.2 B | 1.9.1 A | 1.9.1 B |
|---|---|---|---|---|---|
| 7 | ✅ `280c5c…` | ✅ same | ✅ same | ❌ 22/24 `037256…` | ❌ same as 1.9.1 A |
| 8 | ✅ `1566c5…` | ✅ same | ✅ same | ✅ same | ✅ same |
| 9 | ✅ `539763…` | ✅ same | ❌ 15/24 `49196a…` | ❌ same as 1.8.2 B | ❌ same as 1.8.2 B |

The failures:
- **File 7:** the model added an extra record (Northtown) at row 7 and dropped Ironmere, scoring 22/24.
- **File 9:** the model skipped Springstead (row 16), so every later record is off by one, scoring 15/24.

Every code and every returned value is correct. Only the record order is off.

### Observations

- **The video reproduces exactly on Splash 1.8.2.** Profile A gives byte-identical answers to the video for all three files, at the same speed (53.6 against 53.9 tok/s), even though this Mac has twice the RAM.
- **Accuracy depends on both the Splash version and how the experts are held in memory.**
  - File 9 is borderline. 1.8.2 gets it right only with streamed experts (A). The resident-experts path (B) and both 1.9.1 profiles all produce the same skipped-record answer.
  - File 7 broke only on 1.9.1.
  - Each case is one row going wrong, so the small numerical differences between these settings are enough to change the result. One run per file can't separate engine quality from luck on these prompts.
- **1.9.1's output changes between server starts.** Two later 1.9.1 B runs, from the [co-hosting test](../cohost/README.md), returned the video's correct answer for file 7 (`280c5c…`). The table's 1.9.1 B run failed file 7. File 9 failed every time, but with three different wrong answers (`49196a…` twice, `08a997…` once). So the 1.9.1 results above are one sample each, not a fixed result. Splash's own help says its default `--verify-rows auto` can make greedy output differ from run to run. All 1.8.2 runs matched their earlier answers.
- **Speed:** with all experts in RAM (B), generation runs about 3.2× faster (about 175 tok/s) on a 32 GB Mac. With the video's memory cap, this M6 runs at the same speed as the video's 16 GB Mini.
- **1.9.1 vs 1.8.2:** 1.9.1 shows the first text about 6–8 s sooner and generates slightly faster. On this test it scores 61/72 against 72/72 (A) or 63/72 (B) for 1.8.2.

Splash 1.8.2 was run from the release tarball named in the Homebrew tap's 1.8.2 formula (`splash-1.8.2-arm64-macos26.tar.gz`, sha256 `8c4c9fa8…ecbd`). It was extracted into its own folder, next to the Homebrew 1.9.1 install.
