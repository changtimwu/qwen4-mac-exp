# Survey: Qwen3-ASR on the Apple Neural Engine (ANE)

Plan: [issue #1](https://github.com/changtimwu/qwen4-mac-exp/issues/1). Surveyed 2026-12-23 through web research only. **Nothing here has been run on this Mac yet.**

Every speed figure below comes from the projects' own published benchmarks, measured on M3, M4 or M5 machines. None was measured on an M6, and the vendors' numbers are self-reported.

## Why

In the [co-hosting test](../benchmarks/cohost/README.md), Qwen3-ASR-0.6B ran on the GPU (Torch MPS) next to Splash. Sharing the GPU slowed ASR about 4× and Splash generation by 17%. Splash doesn't use the ANE for Qwen4-35B-A3B, so the ANE sits idle while Splash runs. The target is to keep ASR off the GPU entirely.

## Summary

| Option | Model | Runs on | Published speed | WER | Languages | Notes |
|---|---|---|---:|---:|---|---|
| **speech-swift**, Core ML | Qwen3-ASR-0.6B INT8 | ANE, encoder and decoder (claimed) | ~10× real-time (M5 Pro) | 3.02% | 52 | Same model as today. Slower and less accurate than its MLX build. |
| speech-swift, hybrid | Qwen3-ASR-0.6B | Encoder on ANE, decoder on GPU (MLX) | — | — | 52 | Still uses the GPU |
| speech-swift, MLX (reference) | Qwen3-ASR-0.6B 8-bit | GPU | ~66× | 1.82% | 52 | |
| Argmax Pro SDK | Qwen3-ASR ~2B ("qwenasrkit-pro") | ANE (claimed) | ~10× | 8.1 (their test set) | 30 | Paid |
| **FluidAudio** | Parakeet TDT v3 / Ultra | ANE | ~150× (M5 Pro, macOS 27) | 2.1–2.3% | 25 European | Free CLI. Doesn't support Qwen3-ASR. |
| FluidAudio | SenseVoice-Small / Paraformer | ANE | 382× / 85× | 3.09% / 2.12% CER (AISHELL-1) | Chinese | |
| WhisperKit | Whisper (up to large-v3 turbo) | ANE, encoder and decoder by default | 35–111× for base/small (M4) | — | ~99 | Open source, local server |
| Apple SpeechTranscriber | Apple's own model | ANE + CPU (per Argmax) | ~70× (M4) | 14.0 (earnings22) | ~10 at launch, including Chinese and Cantonese | `yap` CLI. Model is managed by the OS. |
| whisper.cpp + Core ML | Whisper | Encoder on ANE, decoder on Metal GPU or CPU | — | — | ~99 | Decoder still uses the GPU unless built without Metal |
| llama.cpp (b8769+), sherpa-onnx, MLX ports | Qwen3-ASR | GPU or CPU | — | — | 52 | Not ANE |

WER is the word error rate; CER is the character error rate, used for Chinese. Figures are on LibriSpeech test-clean unless another test set is named. "Real-time" means audio length divided by processing time.

At those published speeds, a 55 s clip would take:

| | Alone | While Splash generates |
|---|---:|---:|
| Qwen3-ASR on MPS, measured here | 2.3 s | 9.1 s |
| Qwen3-ASR Core ML on ANE, estimated | ~5–6 s | about the same (no GPU contention, if the decoder really runs on the ANE) |
| Parakeet on ANE, estimated | well under 1 s | about the same |

## Findings

### Qwen3-ASR itself

- **Model:** an AuT audio encoder, then a projector, then a Qwen3 decoder.
  - 0.6B: a 180M-parameter encoder and a Qwen3-0.6B decoder.
  - 1.7B: a 300M-parameter encoder and a Qwen3-1.7B decoder.
- **Usage limits:** up to 1,200 s of audio per request; 52 languages and dialects (30 languages plus 22 Chinese dialects); Apache-2.0.
- **Official runtimes:** Transformers and vLLM. There is no official ANE build. ([model card](https://huggingface.co/Qwen/Qwen3-ASR-0.6B), [paper](https://arxiv.org/html/2601.21337))

### Existing ANE ports

- **[aufklarer/qwen3-asr-coreml](https://huggingface.co/aufklarer/qwen3-asr-coreml) + [soniqo/speech-swift](https://github.com/soniqo/speech-swift).** This is the only packaged ANE build of Qwen3-ASR-0.6B.
  - **Contents:** an 18-layer encoder, an embedding and a 28-layer decoder. The KV cache is fixed at 1,024 tokens using Core ML's MLState, and weights are INT8-palettized (an INT4 encoder is also available).
  - **Requirements:** macOS 15+.
  - **How to run it:** speech-swift (1.3k stars, no tagged releases) includes a `speech-server` with an OpenAI-compatible `/v1/audio/transcriptions` endpoint, the same API as today.
  - **Published results** ([benchmarks](https://soniqo.audio/benchmarks), M5 Pro): Core ML INT8 runs at 10.2× real time with 3.02% WER, against 66× and 1.82% for MLX on the GPU. An earlier Core ML export scored 24.88% WER before it was rebuilt.
  - **Unverified:** whether the decoder actually lands on the ANE in "full Core ML" mode.
  - **Limit:** the 1,024-token KV cache caps how long one request can be, so long audio needs chunking.
- **Argmax Pro "qwenasrkit-pro".** A Qwen3-ASR (~2B) build with an 8-bit decoder, split into chunks to fit ANE limits. It is listed at 10× real time and requires the paid Pro SDK. ([docs](https://app.argmaxinc.com/docs/guides/managing-models))
- **Failed attempt: [Reza2kn/mega-asr-coreml](https://huggingface.co/Reza2kn/mega-asr-coreml)** (a fine-tune of Qwen3-ASR-1.7B).
  - The ANE compiler failed, and the model wouldn't load with `CPU_AND_NE`.
  - FP16 produced NaN logits in RMSNorm and attention, so it fell back to fp32 on the GPU.
- **Core AI ports (1.7B, macOS 27).** These have a 30 s clip limit, and their file layout suggests they run on the GPU.
- **[FluidAudio](https://github.com/FluidInference/FluidAudio):** Qwen3-ASR is listed as "evaluated, not supported".

### ANE-native alternatives

- **FluidAudio Parakeet TDT v3 / Ultra.** About 150× real time with about 2.2% WER on an M5 Pro with macOS 27. FluidAudio states that its models run on the ANE and avoid the GPU. There's a CLI: `swift run fluidaudiocli transcribe audio.wav`. Parakeet v3 covers English plus 24 other European languages, with no Chinese. For Chinese, FluidAudio offers SenseVoice-Small or Paraformer. ([benchmarks](https://raw.githubusercontent.com/FluidInference/FluidAudio/main/Documentation/Benchmarks.md))
- **[WhisperKit](https://github.com/argmaxinc/WhisperKit).** By default its encoder and decoder both target `.cpuAndNeuralEngine` on macOS 14+. It ships a CLI and an OpenAI-compatible local server.
- **Apple SpeechAnalyzer / SpeechTranscriber (macOS 26+).** Runs fully on device, and the OS manages the model.
  - **Command line:** the [`yap`](https://github.com/finnvoor/yap) CLI (`brew install yap`).
  - **Languages:** about 10 at launch, including Chinese and Cantonese.
  - **Reported speed:** about 70× real time on an M4 (Argmax). One developer reported 74–89× on noisy Chinese at 34% CER.
- **whisper.cpp + Core ML.** Only the encoder runs on the ANE; the decoder uses ggml, which runs on the Metal GPU by default.

### Converting Qwen3-ASR yourself

- **Encoder: straightforward.** It's Whisper-style with fixed windows, which suits the ANE.
- **Decoder: the hard part.**
  - It needs fixed shapes and a stateful KV cache (coremltools `ct.StateType` / MLState, macOS 15+).
  - FP16 can overflow (the mega-asr NaNs).
  - Small step-by-step decoding can run faster on the CPU than on the ANE, because each ANE call has overhead.
- **Useful references:**
  - Apple's [ml-ane-transformers](https://github.com/apple/ml-ane-transformers): a (B, C, 1, S) layout, `nn.Conv2d` in place of `nn.Linear`, attention split per head, and as few reshapes as possible.
  - [ANEMLL](https://github.com/Anemll/Anemll) (v0.3.5 beta): already converts Qwen3-0.6B and 1.7B to the ANE, with 512–4096 tokens of context and models split into chunks.
- **Shapes:** fully flexible input shapes (RangeDim) fall back off the ANE for anything but the default shape. A fixed set of shapes (EnumeratedShapes) can stay on it.
- **New in macOS 27:** Apple's "Core AI" succeeds Core ML. Core ML is still supported. How Core AI handles a KV cache on the ANE isn't documented yet.
- **Effort:** this is a multi-week project. The existing speech-swift port has already solved these problems.

### Checking that a model really runs on the ANE

- Load it with `computeUnits = .cpuAndNeuralEngine` (`ct.ComputeUnit.CPU_AND_NE`), which leaves the GPU out entirely.
- Watch power use with `sudo powermetrics --samplers ane_power,gpu_power` while transcribing. GPU power should stay flat. These readings are estimates and can understate the ANE.
- Use Instruments: the Core AI template on macOS 27 has Neural Engine and GPU tracks, or use the Xcode Core ML performance report, which shows the compute unit for each layer.
- `MLComputePlan` (macOS 14.4+) reports the device chosen for each operation.

## Recommendation

1. **To keep Qwen3-ASR (same model, 52 languages): try speech-swift's Core ML Qwen3-ASR-0.6B first.**
   - **Expected speed:** about 5–6 s per 55 s alone. That's slower than MPS alone (2.3 s) but should beat MPS under contention (9.1 s), if it really stays off the GPU.
   - **Checks:** confirm with powermetrics that the GPU stays idle, then re-run `benchmarks/cohost`.
   - **Watch out for:** WER (3.0% against 1.8% on MLX in their test) and the 1,024-token KV cache limit.
2. **For English or European languages: FluidAudio Parakeet TDT v3.** It should be 20× or more faster and also free the GPU.
3. **For Chinese: FluidAudio SenseVoice-Small, or Apple's SpeechTranscriber via `yap`.**
4. **Don't build a custom conversion yet.** The existing port covers the same ground.

## Sources

Linked inline above. Further pages:
- Argmax's Apple SpeechAnalyzer comparison: https://www.argmaxinc.com/blog/apple-and-argmax
- WhisperKit paper: https://arxiv.org/abs/2507.10860
- coremltools stateful models: https://apple.github.io/coremltools/docs-guides/source/stateful-models.html
- coremltools flexible inputs: https://apple.github.io/coremltools/docs-guides/source/flexible-inputs.html
- sherpa-onnx Qwen3-ASR: https://k2-fsa.github.io/sherpa/onnx/qwen3-asr/index.html
- llama.cpp b8769 (Qwen3-ASR audio support): https://newreleases.io/project/github/ggml-org/llama.cpp/release/b8769
- Core AI announcement: https://infoq.com/news/2026/06/apple-core-ai-wwdc
