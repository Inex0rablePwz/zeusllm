[**English**](ARCHITECTURE.md) | [Русский](ARCHITECTURE.ru.md)

# ZeusLLM — architecture

## Principles

1. **Technology baseline.** The core and CUDA engine are built with C++20 and CUDA; open format standards are used (GGUF, BPE, block quantization formats).
2. **Ampere-first (sm_86).** Target hardware is a single RTX 3090 24 GiB; uses fp16/bf16/int8 tensor cores (`mma.sync`), dp4a, cp.async, CUDA graphs.
3. **GGUF in place.** Weights are read directly from GGUF without repacking; quantized tensors are decoded on the fly, part of the weights is kept in TMat Q8.
4. **Measurability.** Every change is verified by greedy output parity (`--batch-test`, id parity) and prefill/decode measurements (`docs/BENCHMARKS.md`).

## Core (`zeus_core`)

| Module | Description |
| --- | --- |
| `include/zeus/gguf.hpp`, `src/gguf.cpp` | GGUF v1–v3: mmap, shards, KV metadata, tensor table, bounds checks. |
| `include/zeus/tokenizer.hpp`, `src/tokenizer.cpp` | Byte-level BPE Qwen/GPT-2: vocabulary/merges from GGUF, encode/decode. |
| `include/zeus/quant.hpp`, `src/quant.cpp` | Decoders F32/F16/BF16/Q8_0/Q4_0/Q4_K/Q6_K/IQ* → fp32 (reference and tables). |
| `include/zeus/model.hpp`, `src/model.cpp` | `qwen4exp` config parsing, tensor loading, CPU reference. |
| `tools/zeus-gguf`, `zeus-tokenize`, `zeus-cli` | GGUF inspector, tokenizer, simple CPU CLI. |

## CUDA engine (`zeus_cuda`)

- **`qwen4_runner.cu`** — `Qwen4Runner`: weight loading, state pools, single-token / batch / prefill-chunk forward, speculative verification and rollback, DFlash2 integration, KV management.
- **Weights and GEMV/GEMM**: TMat Q8 (`tmat.cu`, `qfast.cu`), dense dp4a (`gemm_q.cu`), fp16 TC prefill (`prefill_f16.cu`, `prefill_kernels.cu`), MoE (`moe_fast.cu` + grouped prefill), GDN (`prefill_gdn.cu`, fused decode), hyper-connections (`hc.cu`), DFlash2 (`dflash2.cu`).
- **QSA (full attention)**: 10 layers; indexer 4×128, block = 4 tokens, top-k = 2048 cells. Implemented:
  - q8/q4 KV cache (per-32 block, separate code/scale planes; fp32 for `max_ctx ≤ 8192`);
  - GPU cell selection: radix threshold over pool scores + compact sorted list + tail;
  - prefill sparse attention `qsa_attn_sparse2` (2 tokens/block, selected-cell union) and dense prefix ≤2048 tokens via fp16 mirror;
  - KV streaming for large `max_ctx`.
- **DFlash2**: `DF2P v1` loader (Q4_0→TMat Q8, BF16 selector codebooks), 5-layer block, GQA 16q/2kv hd128 with SWA, selector-lattice top-16/rank-256, CUDA graph for the block and `context_add`, taps from layers [19,23,27,31,35].

## KV streaming (full context up to 1M)

- Page = 4 tokens = one indexer block. The authoritative K/V copy of all QSA layers (10 trunk + MTP) lives in pinned mapped host RAM (identity layout, q8/q4).
- VRAM holds a pool of resident slots (default 81920 cells/layer = 20480 blocks, ~0.96 GiB for 11 layers).
- `page_table[block]` = slot or −1 (residency map). Before attention, `kv_stream_resolve_kernel`:
  1. epoch-marks used slots;
  2. claims missing blocks (`-1 → -2`) and builds the miss list;
  3. picks CLOCK victims without touching slots used in this call;
  4. `kv_stream_copy_kernel` copies misses host→VRAM (zero-copy reads of pinned memory).
- New token writes always go to the host copy and to the VRAM slot if the block is resident; slots never go stale.
- Prefill: one-layer staging pool in VRAM; the layer's H2D prefix runs on `stream2_` (prefetch of the next QSA layer starts right after current attention), chunk D2H runs on the main stream; synchronization via events.
- Indexer pool is exact fp32 (64 MiB per layer at 1M); `idx_raw` ring 4096, `d_h_hist` ring 1024, fp16 KV mirror cap 4096.

## Speculative decoding

- **DFlash2** (`--dflash2 --spec 32 --spec-m 5`): the drafter produces up to 4 draft tokens per step; verify batch M=5 checks the anchor + drafts; GDN/PLE states are saved in snapshots for rollback (`ZEUS_SNAP_ROWS = spec_m`).
- **MTP** (`draft_step` with `blk.40` + `nextn.*`): used for short prompts (<128 tokens) or when DFlash2 is unavailable.
- Short/medium prompts reach ~300 tok/s (p512, accept 89%); on long context speed is determined by indexer/attention and is 80–120 tok/s.

## Glimmer engine (`zeus-glimmer`)

`GlimmerRunner` implements `muse-glimmer`: 52 layers, pre/post RMSNorm subblocks, gated GQA 32/2 with head dim 128,
sliding-window 2048 layers (`i%4!=3`, RoPE on Q/K) and global NoPE layers (`i%4==3`), SwiGLU, softmax-free logit scale
+ softcap. Linear weights are converted once at upload into `Q5G32` strip tiles (8-row strips × 256-col blocks:
5-bit two's-complement codes, 8-bit per-32 integer multipliers, fp32 block scale); INT8 `mma.m16n8k32` kernels
handle prefill/verify and a `dp4a` kernel handles T=1 decode. Attention quantizes Q/K per 128-dim head and stores V
as dequantized float; dot products use `dp4a`/`redux.sync.add`, gating reproduces the BFloat16 rounding points.
Chat templates are rendered by the Jinja2-subset interpreter (`src/jinja.cpp`); `--encode-chat` validates ids.

`GlimmerDraft` loads the `dflash` GGUF (5 layers, 8 KV heads, SWA 2048, dynamic 2-tap conv, bigram selector with
rank-256 codebook and top-16 candidates) and uses target taps from layers `[1,13,25,37,49]`. `--draft-gguf` enables
16-token speculative rounds with greedy acceptance; draft embeddings are staged from host memory per round.

## Limitations

- Supports the `qwen4exp` architecture (Qwen4-35B-A3B) and sm_86; server and API are outside this repository.
- One active request; batching is only used for speculative verification.
- Prefill indexer scoring is O(N²) in context; acceleration path: tensor-core block scores / int8 pool shadow.
