[**English**](README.md) | [Русский](README.ru.md)

# ZeusLLM

**CUDA inference engine for Qwen4-35B-A3B (`qwen4exp`) on NVIDIA Ampere (sm_86 / RTX 3090 24 GiB).**
C++20 + CUDA: GGUF stack, byte-level BPE tokenizer, CUDA kernels and a DFlash2 speculative decoder.

<div align="center">
  <img src="assets/banner.svg" alt="ZeusLLM — Qwen4-35B-A3B inference engine for CUDA sm_86" width="100%">
</div>

<div align="center">

![C++20](https://img.shields.io/badge/C%2B%2B-20-blue)
![CUDA](https://img.shields.io/badge/CUDA-sm__86%20(Ampere)-76B900)
![Context](https://img.shields.io/badge/context-up%20to%201M-6f42c1)
![Decode](https://img.shields.io/badge/DFlash2-up%20to%20300%20tok%2Fs-0a7f5a)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

## Key features

- **Full 1,048,576-token context on a single RTX 3090 24 GB.**
  Quantized q8/q4 KV cache + KV streaming: the authoritative K/V copy lives in pinned host RAM; VRAM holds a pool of resident pages (page = 4 tokens = one indexer block) with a `page_table` residency map, GPU resolve with CLOCK eviction and zero-copy miss copies. Prefill streaming uses a one-layer staging pool and DMA prefetch of the next QSA layer. At `max_ctx=1M` with DFlash2: 11.69 GiB pinned RAM, 1.8–2.8 GiB free VRAM after `pf_init`.
- **QSA without a fixed context limit.** GPU cell selection: radix threshold over pools + compact sorted list + tail; dense path only for the first ~2K tokens, then top-2048 cells (512 blocks).
- **DFlash2 speculative decoding.** Drafter `DF2P v1`: 5-layer block, selector lattice, CUDA graphs for the block and verify; ~300 tok/s on p512 (accept 89%). Short prompts fall back to the MTP block automatically.
- **sm_86 performance.** TMat Q8 GEMV/GEMM, dense dp4a, fp16 tensor-core prefill, fused GDN/HC/QSA/MoE, batched verify, CUDA graphs, adaptive prefill chunks and buffer budgets.
- **Complete stack.** GGUF v1–v3 (mmap, shards, all KV types), byte-level BPE Qwen/GPT-2, quant decoders, CTest suite, CLI utilities. No external runtime dependencies.
- **Verifiable.** Bit-exact parity tests (`--batch-test`, stream vs resident), benchmark journal and test protocol in `docs/`.

## Results

RTX 3090 24 GiB, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, greedy. DFlash2 `--spec 32 --spec-m 5`; accept varies with the prompt. Full protocol: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), [`docs/TESTS.md`](docs/TESTS.md).

<div align="center">
  <img src="assets/benchmarks.svg" alt="ZeusLLM benchmarks: decode and prefill throughput" width="100%">
</div>

| Mode | Context | Prefill | Decode | Notes |
| --- | ---: | ---: | ---: | --- |
| p512 (560 tok) | 8192 | 3.7–3.9k tok/s | **295–301 tok/s** | accept 25/28 (89%), verify 13.3–13.4 ms |
| p1400 (1610 tok) | 8192 | 5.0–5.2k tok/s | 261–279 tok/s | |
| p3300 (3500 tok) | 8192 | ~5.0k tok/s | 227–237 tok/s | |
| p6500 (7000 tok) | 8192 | ~5.0k tok/s | 219–227 tok/s | |
| p6500 (7001 tok) | 1M stream | **4.6k tok/s** | 88–95 tok/s | q8 KV streaming |
| p32k (35k tok) | 1M stream | ~4.1k tok/s | 114–118 tok/s | ids = resident |
| p100k (105k tok) | 1M stream | 3.5–3.6k tok/s | 94–96 tok/s | ids bit-exact = resident |
| p300k (315k tok) | 1M stream | ~2.1k tok/s | ~79 tok/s | q8 KV streaming |

## Comparison

RTX 3090 24 GB, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, greedy. Measurement conditions differ (see notes below).

<div align="center">
  <img src="assets/comparison.svg" alt="ZeusLLM vs Strata vs llama.cpp on RTX 3090" width="100%">
</div>

| Metric | ZeusLLM | Strata | llama.cpp |
| --- | --- | --- | --- |
| Prefill p6500 (7k tokens) | **5.04k tok/s** (1388 ms) | 4.65k tok/s (production config, 6.48k prompt) | 3.06k tok/s (build b308, CUDA defaults) |
| Prefill p512 (560 tokens) | 3.3–3.8k tok/s | 3.32k tok/s (1.38k prompt) | 0.83–1.08k tok/s |
| Decode plain (p512) | 106 tok/s | not measured separately | 119 tok/s |
| Decode speculative (p512) | **300 tok/s** (DFlash2 m5, accept 89%) | ~200 tok/s (production spec config) | not measured |
| Full 1M context on one 24 GB GPU | **Yes**: q8 KV streaming; 11.69 GiB pinned host KV, 1.8–2.8 GiB free VRAM; p100k 3.56k prefill / 96 decode | Documented on 3×V100: 2.9k tok/s reading 560k new tokens, 110 tok/s decode, 3.09 GiB pinned K/V | Not measured; fp16 KV at 1M is ≈ 40 GiB > 24 GB |
| Greedy token parity on same GGUF | matches reference: `11751 13 561 6511` | — | matches reference: `11751 13 561 6511` |

Notes:
- ZeusLLM: this repository; DFlash2 `--spec 32 --spec-m 5`, q8 KV streaming for 1M.
- Strata: production config measured on the same RTX 3090 (same model alias); 1M figures are published for a 3×V100 setup, not a single 3090.
- llama.cpp: build `b308-72a780e`, CUDA backend, `ngl 99`, defaults; 1M context was not tested.

## Build

Requirements: Linux, CMake ≥ 3.24, C++20 compiler; for CUDA — CUDA 12.x and an sm_86 GPU (RTX 3090/3080/3060).

```bash
# core, CLI utilities and unit tests
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# CUDA engine (zeus-gpu + kernel benchmarks)
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DZEUS_BUILD_CUDA=ON
cmake --build build-cuda --target zeus-gpu -j8
```

Also available: `CMakePresets.json` (`cmake --preset cuda && cmake --build --preset cuda`) and `./scripts/build_cuda.sh`.

## Models

Weights are not included in this repository. You need:
1. Qwen4-35B-A3B GSQ-RCO IQ3_XXS GGUF (2 shards).
2. Optional `qwen4-dflash2.pack` for DFlash2 (`--dflash2 /path/to/qwen4-dflash2.pack` or `ZEUS_DFLASH2`/`ZEUS_DF2_PACK`).
3. The MTP block `blk.40` / `nextn.*` inside the GGUF for the short-prompt MTP fallback.

## Usage

```bash
# generation; default context is 8192 (--max-ctx 0 = model context_length)
./build-cuda/zeus-gpu model.gguf --prompt "Hello!" --max-new 64

# DFlash2 decoding
./build-cuda/zeus-gpu model.gguf \
  --prompt-file prompt.txt --max-new 128 \
  --dflash2 qwen4-dflash2.pack --spec 32 --spec-m 5

# full context up to 1M (KV streaming is enabled automatically)
./build-cuda/zeus-gpu model.gguf \
  --prompt-file long.txt --max-new 32 \
  --max-ctx 1048576 --dflash2 qwen4-dflash2.pack --spec 32 --spec-m 5

# batched forward parity check
./build-cuda/zeus-gpu model.gguf --tokens "9707 11 13 4872 78" --batch-test 5
```

### `zeus-gpu` options

| Option | Description |
| --- | --- |
| `--prompt`, `--prompt-file` | prompt string or file |
| `--tokens "id id ..."` | prompt as token ids |
| `--max-new N` | tokens to generate (in speculative mode use `--spec N`) |
| `--max-ctx N` | context size; `0` = GGUF `context_length` (1,048,576) |
| `--dflash2 [path]` | enable DFlash2 drafter |
| `--spec N`, `--spec-m M` | speculative generation, window M (2..8) |
| `--batch-test M` | compare batched forward against sequential (`MATCH`) |
| `--ids-only` | print token ids only |
| `--pf-test`, `--mtp-test` | built-in prefill/MTP checks |

### Environment variables

| Variable | Purpose |
| --- | --- |
| `ZEUS_DFLASH2`, `ZEUS_DF2_PACK` | path to the DFlash2 pack |
| `ZEUS_DF2_MIN_PROMPT` | DFlash2 prompt threshold (128 tokens; shorter uses MTP) |
| `ZEUS_KV_Q8` / `ZEUS_KV_Q4` / `ZEUS_KV_FP32` | force KV format |
| `ZEUS_KV_STREAM=1` / `ZEUS_KV_NO_STREAM=1` | force / disable KV streaming |
| `ZEUS_KV_RESIDENT=N` | resident VRAM cells per QSA layer (default 81920) |
| `ZEUS_KV_DEBUG=1` | print KV mode and memory usage |
| `ZEUS_PREFILL_T=N` | prefill chunk size (adaptive 256/512/1024/2048) |
| `ZEUS_PF_PROF=1`, `ZEUS_PF_VERBOSE=1` | prefill phase profile |
| `ZEUS_SNAP_ROWS=N` | GDN snapshot rows for rollback |

## Muse Glimmer 1.5 30B (`zeus-glimmer`)

`zeus-glimmer` runs `muse-glimmer` GGUFs (52 layers, GQA 32 Q / 2 KV, sliding-window 2048 on `i%4!=3`,
NoPE global layers on `i%4==3`, gated attention, SwiGLU, softcap) together with the `dflash` draft GGUF.

- Weights are converted at load time into a tiled strip format (`Q5G32`: 5-bit codes with a per-32 integer
  multiplier and fp32 block scale) and executed by INT8 `mma.m16n8k32` (prefill/verify) and `dp4a` (decode) kernels.
- Attention quantizes Q/K/V per 128-element head; V is kept as dequantized float, Q/K dot products use `dp4a`
  and the gated output follows the BF16 rounding points of the model.
- Chat templates use the Jinja2-subset renderer (`src/jinja.cpp`, `trim_blocks`/`lstrip_blocks`), tokenization
  handles the `llama4` pre-tokenizer (digit grouping and contractions) and `--encode-chat` prints token ids.
- DFlash draft (`--draft-gguf`): 5 layers, SWA window 2048, dynamic 2-tap convolutions, bigram selector codebook,
  target taps at layers `[1,13,25,37,49]`; speculative rounds verify 16 tokens in one target pass.

```bash
# chat with the model's Jinja template
./build-cuda/zeus-glimmer Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --prompt "What is 37 times 19? Answer in digits only." --chat \
  --reasoning-effort low --current-date 2026-12-29 --max-new 64

# tooling: tokenizer/draft spec decoding / template ids
./build-cuda/zeus-glimmer M.gguf --draft-gguf dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --prompt "..." --chat --max-new 64 --ids-only
./build-cuda/zeus-glimmer M.gguf --encode-chat --prompt "..." --chat
```

RTX 3090 24 GiB, target IQ3_S + DFlash Q4_K, greedy (prompt 165 tokens, 46-token answer, 5 rounds, tau 9.2):
prefill ~1.1k tok/s (145 ms on p165; 1.33k tok/s on p512), speculative decode 211 tok/s (verify 34 ms/round, propose 9.6 ms/round), ids match the
reference runner exactly; target-only decode ~28 tok/s. VRAM ~19.4 GiB with the draft loaded (token embeddings
for the draft are read from host memory per round).

## Tests and verification

```bash
# unit tests (GGUF, tokenizer, quant)
ctest --test-dir build --output-on-failure

# batched == sequential
./build-cuda/zeus-gpu model.gguf --tokens "9707 11 13 4872 78" --batch-test 5
# -> batch preds: 10417 220 695 1079 13 MATCH

# stream q8/q4 == resident (16k, forced streaming)
ZEUS_KV_STREAM=1 ./build-cuda/zeus-gpu model.gguf --max-ctx 16384 \
  --tokens "9707 11 13 4872 78" --batch-test 5
ZEUS_KV_STREAM=1 ZEUS_KV_Q4=1 ./build-cuda/zeus-gpu model.gguf --max-ctx 16384 \
  --tokens "9707 11 13 4872 78" --batch-test 5

# 1M streaming + prefill phase profile
ZEUS_KV_DEBUG=1 ZEUS_PF_PROF=1 ./build-cuda/zeus-gpu model.gguf \
  --max-ctx 1048576 --dflash2 qwen4-dflash2.pack \
  --prompt-file p100k.txt --max-new 34 --spec 32 --spec-m 5 --ids-only
```

Latest results: CTest passes; `--batch-test 5` is `MATCH` (fp32 8192, q8/q4 stream 16384); stream vs resident ids are bit-exact (16k, 35k, 105k); p512 DFlash2 — 294–301 tok/s (accept 89%, verify 13.3–13.4 ms); p100k at 1M — prefill 3.56k tok/s, spec 96 tok/s, ids = resident. Details: [`docs/TESTS.md`](docs/TESTS.md).

## Architecture

- **`zeus_core`**: GGUF reader, tokenizer, quant semantics, CPU reference.
- **`zeus_cuda`**: sm_86 kernels, `GlimmerRunner`/`GlimmerDraft` (Muse Glimmer 1.5 30B, Q5G32 strip weights, INT8 IMMA/dp4a, DFlash) and `Qwen4Runner` — GDN (fused conv/state), QSA (indexer, q8/q4 KV, streaming resolve, sparse2 attention), hyper-connections, PLE, MoE top-8 + shared, batched verify with snapshots and rollback, DFlash2 drafter.
- **KV streaming**: page = 4 tokens; only resident pages live in VRAM; `page_table` is the residency map; `kv_stream_resolve_kernel` updates epoch marks, claims misses, picks CLOCK victims; `kv_stream_copy_kernel` copies host→VRAM (zero-copy). Token writes go to the host copy and to the VRAM slot if the block is resident.
- **Prefill**: chunks up to 2048 tokens, fp16 TC GEMM, TMat Q8, fused Q/K/V, adaptive `pf_scores` and Tmax; one-layer staging with H2D prefetch of the next QSA layer on `stream2_`.

<div align="center">
  <img src="assets/architecture.svg" alt="ZeusLLM architecture" width="100%">
</div>

<div align="center">
  <img src="assets/kv_streaming.svg" alt="KV streaming pipeline" width="100%">
</div>

More: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Documentation

| Document | Contents |
| --- | --- |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | core and CUDA engine architecture, QSA, KV streaming, DFlash2 |
| [`docs/TESTS.md`](docs/TESTS.md) | test protocol: unit tests, parity, benchmarks, expected results |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | methodology and prefill/decode/memory tables |
| [`docs/PLAN.md`](docs/PLAN.md) | status and next steps |

## Repository layout

```
include/zeus/   core and CUDA runner headers
src/            core: GGUF, tokenizer, quant, model
src/cuda/       CUDA kernels, Qwen4Runner, DFlash2, prefill
tools/          zeus-gpu, zeus-glimmer, zeus-gguf, zeus-tokenize, kernel benchmarks
tests/          unit tests (CTest)
scripts/        build_cuda.sh, sync_to_host.sh
docs/           architecture, tests, benchmarks, plan
```

## Limitations

- Supports `qwen4exp` (Qwen4-35B-A3B, `zeus-gpu`) and `muse-glimmer` (Muse Glimmer 1.5 30B, `zeus-glimmer`, optional DFlash draft) on sm_86; no HTTP server/API yet.
- One active request; batching is used for speculative verification.
- Long-context prefill is 2–4.6k tok/s: QSA indexer scoring is quadratic in context (~25% of chunk time at 100k); the next step is block scores on tensor cores / a quantized pool shadow.

## License

MIT — see [`LICENSE`](LICENSE).
