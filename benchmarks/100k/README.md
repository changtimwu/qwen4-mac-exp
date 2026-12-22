# 100K retrieval benchmark (approximation)

This approximates the reference video's [100K test](https://github.com/Barty-Bart/local-ai-resources/tree/main/youtube/2026-12-20-qwen-4-16gb-mac-mini/benchmark-100k). It is the same task as the [40K benchmark](../40k/README.md), run on documents of about 100,000 tokens.

> [!IMPORTANT]
> **These are not the video's prompts.** The reference publishes only hashes and results for its 100K test, not the documents. Its answer hashes equal its 40K answer hashes, so its 100K documents ask for the same 24 records and 3 codes. `build.py` builds comparable documents from the published 40K ones. Results here are close to the video's, not a byte-identical reproduction.

## How the documents are built

`build.py` takes each 40K document (940 numbered notes, 3 signed decision lines, and a closing question) and does the following:

1. Keeps every original note, decision line and the question.
2. Inserts about 1,350 synthetic filler notes. Each is built from the documents' own vocabulary in their four note styles, and the notes are spread evenly through the gaps between the target blocks. Nothing goes inside a target block, and each decision line still sits right before its block.
3. Renumbers all notes and rewrites the question's three ranges. The target blocks end up at about 3%, 50% and 98% of the document.
4. Adds filler until the prompt is just under 100,000 tokens, measured with the model's own `tokenizer.json`. The server reports 99,965–99,989 prompt tokens.

The expected answers are unchanged, so `../40k/run.py` grades them exactly as before.

```sh
P=$(brew --prefix incoai/tap/splash)/libexec   # its Python has the tokenizers package
$P/python/bin/python3 build.py \
  --bank local-ai-resources/youtube/2026-12-20-qwen-4-16gb-mac-mini/benchmark-40k/files.json \
  --tokenizer "$HOME/Library/Application Support/Splash/models/.resolved/<id>/tokenizer/tokenizer.json"

# Video's 100K profile (A). Leave out --expert-memory for profile B.
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS --offline \
  --language-only --max-concurrent-requests 1 --reasoning-effort none \
  --kv-format nvfp4 --state-format bf16 --ple-memory 64M --max-cache-disk 0 \
  --max-context 102400 --expert-memory 5400M

python3 ../40k/run.py --bank files-100k.json --prefix n100 --out results --label my-run
```

Each request carries a fresh `cache_salt`, and every run reported 0 reused prompt tokens.

## Results (2026-12-23, Apple M6, 32 GB, macOS 27.0.1)

| Splash | Profile | Median tok/s | First text | Total | Records /72 | Codes /9 | Golden |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.8.2 (video, 16 GB M6, its own 100K prompts) | A: 5400M | 43.36 | 80.0 s | 97.9 s | 72 | 9 | 3/3 |
| 1.8.2 | A: 5400M (29% of experts in RAM) | **46.34** | 76.3–77.2 s | ~93 s | 69 | 9 | 2/3 |
| 1.8.2 | B: auto (all 16.6 GB in RAM) | 165.51 | ~71.5 s | ~76 s | 69 | 9 | 2/3 |
| 1.9.1 | B: auto (all 16.6 GB in RAM) | **170.57** | **~52 s** | **~57 s** | 69 | 9 | 2/3 |

Answers per file:

| File | Video 100K | All three setups here |
|---|---|---|
| 7 | ✅ `280c5c…` | ✅ byte-identical to the video |
| 8 | ✅ `1566c5…` | ✅ byte-identical to the video |
| 9 | ✅ `539763…` | ❌ 21/24 (`b8b839…`, identical in all three setups). Skipped Brighttown in the final block, so rows 22–24 shifted. |

### Observations

- **Speed reproduces.** With the video's 5400M cap, this M6 generates at 46 tok/s, and the first text arrives after 77 s. The video reported 43 tok/s and 80 s.
- **Accuracy:** files 7 and 8 give exactly the video's answers. File 9 fails the same way on every engine setup, so the cause is the prompt, not the engine. Its document here differs from the video's, which isn't published. It is the same file that was borderline at 40K.
- **Resident experts:** with all experts in RAM, generation runs about 3.5× faster (about 170 tok/s). At 100K, the wait for the first text dominates the total time.
- **1.9.1 reads long prompts faster:** the first text arrives after about 52 s, against 71.5 s on 1.8.2 with the same flags. That's a 27% faster prefill, which matters more than generation speed at this length. At 100K, 1.9.1 gives the same answers as 1.8.2.
