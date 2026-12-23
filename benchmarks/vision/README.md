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

## Real receipt photos (CORD)

**Data:** the first 20 photos (rows 0–19) of the test split of [CORD](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (`naver-clova-ix/cord-v2`, CC-BY-4.0). These are phone photos of Indonesian receipts, each with a human transcription. They include crumpled paper, faded printing, shadows, receipts held in a hand and coloured backgrounds. Sizes range from 432×648 to 2304×4096.

**Task:** `receipts.py` sends each photo as a base64 JPEG and asks for JSON: each item's name, quantity and price, plus subtotal, discount, tax, total, cash and change. It then compares every field in the transcription with the answer. Names are compared on letters and digits only, and numbers on digits only. Settings: temperature 0, `--reasoning-effort none`, same server flags as above.

```sh
mkdir -p img
curl -s "https://datasets-server.huggingface.co/rows?dataset=naver-clova-ix%2Fcord-v2&config=default&split=test&offset=0&length=20" -o rows.json
python3 -c "import json,urllib.request as u
for r in json.load(open('rows.json'))['rows']: u.urlretrieve(r['row']['image']['src'], f\"img/cord-test-{r['row_idx']}.jpg\")"
python3 receipts.py rows.json img results/my-run.json
```

### Results (2026-12-23, Splash 1.9.1, vision on)

| | Fields |
|---|---:|
| Automatic score | 175/188 (93%) |
| After checking each miss by eye | **182/188 (97%)** |
| Receipts with every field right (automatic) | 12/20 |

I looked at the photo for each of the 13 misses:

- **7 weren't the model's fault:**
  - The transcription has typos. The receipt prints "CHOCO CUSTARD PASTRY" and "MANGGO", and the model read them correctly (rows 6 and 16).
  - The grader looked in the wrong place. CORD stores some prices under `itemsubtotal` (row 12), and some items as sub-items of the line above (row 16), so they didn't line up. CORD also gives one subtotal as a list (row 13). In row 9, the "1" that CORD keeps in the item name was returned as the quantity.
- **6 were real errors, across 4 receipts:**
  - Row 7, 2 fields: on very faded blue printing, it read "909" as "709" and "10,091" as "10,071". Its numbers then no longer added up to the printed total of 111,000, and it didn't notice.
  - Row 18, 2 fields: the item line wraps ("Propolis Cair 1" / "156000"), and it reported 156,000 as the quantity.
  - Row 5, 1 field: it put the 10% "PB-1" restaurant tax under "discount". The amount was right.
  - Row 8, 1 field: it left the "[REG]" prefix off an item name.

The hardest-looking photos were read perfectly: a badly crumpled receipt with faded printing (row 4, 14/14) and a 2304×4096 photo (row 14, 23/23).

**Speed:**

| Photo size | Prompt tokens (image included) | Time per receipt |
|---|---:|---:|
| up to ~960×1280 | 380–1,300 | 1.0–2.6 s |
| 2304×4096 (rows 5 and 14) | ~4,180 | 9.2–9.9 s |

Large photos take longer because there are more image tokens to read. Shrinking photos before sending them, or lowering `--max-image-pixels`, would speed this up. That wasn't tested.

The raw answers and per-field checks are in `results/cord-test-0-19.json`. The photos themselves aren't copied here.

## Chinese document photos (Real5-OmniDocBench)

**Data:** [Real5-OmniDocBench](https://huggingface.co/datasets/PaddlePaddle/Real5-OmniDocBench) (Apache-2.0) re-photographs the 1,355 pages of [OmniDocBench](https://huggingface.co/datasets/opendatalab/OmniDocBench) v1.5 under five real-world conditions, and reuses OmniDocBench's text annotations. I picked one mostly-text Simplified Chinese page from each of 8 document types (no tables or formulas, 300–1,300 characters where possible; the newspaper page has about 3,900). Each was tested in two photo conditions, **Warping** (curled paper) and **Illumination** (uneven light, such as a sunlit stripe): 16 photos, all 2160×3840. The dataset has no Traditional Chinese pages that are mostly text.

**Task:** `chinese_docs.py` sends each photo as a base64 JPEG and asks, in Chinese, for all the body text in reading order as plain text (headers, footers and page numbers excluded). It compares the answer with the page's `text_block` and `title` annotations. `rescore.py` then normalizes both sides: it turns OmniDocBench's LaTeX circled numbers (`$\textcircled{1}$`) into digits, and compares letters and digits only, ignoring punctuation, spaces and fill-in blanks. Score = character accuracy = 1 − edit distance ÷ reference length. Settings: temperature 0, `--reasoning-effort none`, vision on.

### Results (2026-12-23, Splash 1.9.1)

| Page type | Characters | Warped paper | Uneven light | Time |
|---|---:|---:|---:|---:|
| Magazine | 830 | 100% | 98.6% | 13 s |
| Book | 470 | 99.8% | 100% | 10 s |
| Research report | 950 | 96.6%* | 99.9% | 14 s |
| Exam paper | 1,180 | 99.6% | 99.4% | 16 s |
| Colour textbook | 460 | 99.7% | 99.7% | 11 s |
| Handwritten note | 590 | 97.6%* | 97.6%* | 11 s |
| Slide | 470 | 96.4%* | 99.6% | 11 s |
| Newspaper (dense, multi-column) | 3,850 | **85.1%** | **93.6%** | 38 s |
| **Mean** | | | | **97.7%** |

\* Checked by eye: these misses are mostly extra text the model included that the annotation leaves out (the research report's page header, a slide's instruction line, the labels in the note's map legend), not misreads.

- **Handwriting:** the note on curled paper was read almost perfectly. In 3 places the model and the annotation disagree, and the photo shows the model is right ("垂直距离", "坡度", "高低", where the annotation has "重", "玻", "底").
- **Newspaper:** the one weak spot. A whole page of small print in several columns plus adverts: the model misread some names and words (for example "宋" became "王"), skipped an advert and a byline, and mixed up the reading order in places. It did better in the evenly lit photo.
- **Without the normalization**, the mean is 93.7%: the LaTeX circled numbers alone cost the note and the exam paper 15 and 3 points.
- **Speed:** about 10–16 s per page, of which about 9 s is reading the photo (Splash resizes each to about 4,150 image tokens). The newspaper took 38 s to write about 2,400 output tokens.

The answers, the reference text and every score are in `results/real5-omnidocbench-zh.json`; the pages used are listed in `results/real5-omnidocbench-zh-pages.json`. The photos aren't copied here.

```sh
# OmniDocBench.json (42 MB) holds the text annotations
curl -LO https://huggingface.co/datasets/opendatalab/OmniDocBench/resolve/main/OmniDocBench.json
# download each page in results/real5-omnidocbench-zh-pages.json from
# Real5-OmniDocBench-<Warping|Illumination>/<image> into img/<Condition>__<image>
python3 chinese_docs.py OmniDocBench.json results/real5-omnidocbench-zh-pages.json img results/my-run.json
python3 rescore.py results/my-run.json
```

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
