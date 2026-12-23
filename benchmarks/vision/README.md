# Vision: base64 image input

Qwen4-35B-A3B is a vision-language model (Hugging Face tag `image-text-to-text`), and Splash supports images for it. The video's flags include `--language-only`, which skips the vision encoder and refuses image input. This is a quick check of what turning vision on gives and costs.

## How to enable it

Start Splash **without** `--language-only`. The first such start must also leave out `--offline`, so Splash can download the vision encoder (`mmproj-BF16.gguf`, 903 MB) from `unsloth/Qwen4-35B-A3B-GGUF`:

```sh
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS \
  --max-concurrent-requests 1 --reasoning-effort none \
  --kv-format nvfp4 --state-format bf16 --ple-memory 64M --max-cache-disk 0 \
  --max-context 43K --idle-release off
```

Send images in the OpenAI format: a content part `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`. `input_image` parts are accepted too. Splash resizes each image to at most `--max-image-pixels`, which defaults to 4,194,304 pixels (about 2048×2048). Splash refuses video input for Qwen4.

## Test (2026-12-23, Apple M6, 32 GB, macOS 27.0.1, Splash 1.9.1)

`test.png` (800×500, made by `make_image.py`) shows an invoice number, a total, and three coloured shapes.

```sh
python3 ask.py test.png "Describe this image. List the invoice number, the total, and each shape with its color, left to right."
```

Answer, fully correct:

```
- **Invoice Number**: A-7319
- **Total**: $4,826.50

**Shapes (left to right)**:
1. Red circle
2. Blue square
3. Green triangle
```

The request took 0.85 s, with 448 prompt tokens (image included) and 59 output tokens. This was one small, simple image, so it shows the feature works, not how well it handles real documents.

## Memory cost

All experts still fit in RAM. The encoder comes out of the room left for the KV cache:

| | Text only (`--language-only`) | With vision |
|---|---:|---:|
| Wired memory, idle | 22.2 GiB | 23.3 GiB |
| Vision weights | — | 0.84 GiB |
| Splash fixed memory (`fixed_runtime_bytes`) | 20.35 GiB | 21.19 GiB |
| Room for the KV cache (`dynamic_budget_bytes`) | 3.44 GiB | 2.77 GiB (−20%) |

The budget is Splash's fixed 23.96 GiB either way. The effect on the 100K setup, which needs about 3.4 GiB of KV cache, wasn't tested.

## Published vision benchmarks

The [model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)'s text lists no vision scores. Its results image covers 12 benchmarks, and only two involve vision:

| Benchmark | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Qwen3.8-27B | Inkling2 Mini |
|---|---:|---:|---:|---:|
| Chartography (chart understanding) | **27.8** | 24.6 | 27.8 | 22.1 |
| VideoIndex (video understanding) | **52.9** | 51.4 | 51.9 | 44.0 |

- The card gives no scores for the usual image tests, such as MMMU, MathVista, DocVQA or OCRBench.
- It doesn't say whether thinking mode was on. For Chartography, images were run at a minimum of 4096×32×32 pixels.
- Splash can't run video for Qwen4, so VideoIndex can't be reproduced through it.
