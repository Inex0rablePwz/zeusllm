[**English**](TESTS.md) | [Русский](TESTS.ru.md)

# ZeusLLM — tests and verification

All checks were run on an RTX 3090 24 GiB (sm_86), Qwen4-35B-A3B GSQ-RCO IQ3_XXS, CUDA 12.x.
Prompts `p512.txt` (560 tokens), `p1400.txt` (1610), `p3300.txt` (3500), `p6500.txt` (7000),
`p32k.txt` (35005), `p100k.txt` (105015) are repeated test texts; long prompts are convenient to pass via `--prompt-file`.

## 1. Unit tests (`zeus_core`)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Coverage: `test_gguf` (GGUF v1–v3 reading, KV, shards), `test_tokenizer` (BPE encode/decode, special tokens),
`test_quant` (quant decoders vs reference).

## 1.1 Muse Glimmer 1.5 30B (`zeus-glimmer`)

```bash
./build-cuda/zeus-glimmer M.gguf --encode-chat --prompt "What is 37 times 19? Answer in digits only." \
  --chat --reasoning-effort low --current-date 2026-12-29

./build-cuda/zeus-glimmer M.gguf --tokens "200000 15" --max-new 4 --max-ctx 4096 --ids-only
# expected: 220 703 37 25

./build-cuda/zeus-glimmer M.gguf --draft-gguf D.gguf \
  --prompt "What is 37 times 19? Answer in digits only." --chat \
  --reasoning-effort low --current-date 2026-12-29 --max-new 60 --max-ctx 4096 --ids-only
```

Expected: short prompt `220 703 37 25`; chat template ids and greedy output match the reference runner
(`328 19669 200023 3668 373 220 2343 4332 ... 200008`, 46 tokens); DFlash rounds=5, tau=9.2,
speculative ids equal the non-speculative target ids. `test_jinja` in CTest covers control flow, macros,
namespace mutation, filters/tests and whitespace trimming.

## 2. Forward numerical equivalence

### 2.1 Batched == sequential (`--batch-test`)

```bash
./build-cuda/zeus-gpu model.gguf --tokens "9707 11 13 4872 78" --batch-test 5
```

Expected output: `batch preds: 10417 220 695 1079 13 MATCH`.

Three paths are checked:
- `max_ctx=8192` (fp32 KV) → `MATCH`;
- `ZEUS_KV_STREAM=1 --max-ctx 16384` (q8 KV, stream) → `MATCH`;
- `ZEUS_KV_STREAM=1 ZEUS_KV_Q4=1 --max-ctx 16384` (q4 KV, stream) → `MATCH`.

### 2.2 KV streaming == resident

```bash
# same request in both modes, compare token ids
./build-cuda/zeus-gpu model.gguf --max-ctx 131072 --prompt-file p100k.txt --max-new 4 --ids-only
./build-cuda/zeus-gpu model.gguf --max-ctx 1048576 --prompt-file p100k.txt --max-new 4 --ids-only
```

With `max_ctx=1048576` streaming is selected automatically (q8 in pinned host RAM). Verified:
- 16k forced stream: ids match resident (generation and DFlash2);
- 35k (p32k) and 105k (p100k) on 1M stream: ids bit-exact with resident 65k/131k.

### 2.3 DFlash2

```bash
./build-cuda/zeus-gpu model.gguf --dflash2 qwen4-dflash2.pack \
  --prompt-file p512.txt --max-new 1 --spec 32 --spec-m 5 --ids-only
```

Expected: `spec(m=5): 33 tok ... = 294–301 tok/s; accept=25/28 (89%), avg_keep=4.71`,
`draft 2.4–2.5 ms, verify 13.3–13.4 ms, rollback 0.1–0.2 ms`.
For short prompts (<128 tokens) there is an automatic MTP fallback (`ZEUS_DF2_MIN_PROMPT`).

## 3. Full 1M context and memory

```bash
ZEUS_KV_DEBUG=1 ./build-cuda/zeus-gpu model.gguf \
  --max-ctx 1048576 --dflash2 qwen4-dflash2.pack \
  --prompt-file p100k.txt --max-new 34 --spec 32 --spec-m 5 --ids-only
```

Expected debug output: `mode=q8 stream=1 slots=20480 nblocks=262146 host=11.69 GiB`,
free VRAM after `pf_init` `1.8–2.8 GiB` (with DFlash2).

Prefill phase profile:

```bash
ZEUS_PF_PROF=1 ./build-cuda/zeus-gpu model.gguf --max-ctx 1048576 \
  --prompt-file p100k.txt --max-new 1 --ids-only
```

Last chunk of p100k (~103k context): `qsa_idxscore ~165 ms`, `qsa_attn ~145 ms`,
`qsa_selrow ~25 ms`, `moe_exp ~105 ms`, chunk total ~670 ms (~3.0k tok/s locally;
average prefill across the prompt 3.5–3.6k tok/s).

## 4. Benchmarks (fixed commands)

```bash
P="$(cat p512.txt)"
./build-cuda/zeus-gpu model.gguf --dflash2 qwen4-dflash2.pack \
  --prompt "$P" --max-new 1 --spec 32 --spec-m 5 --ids-only

# long context
./build-cuda/zeus-gpu model.gguf --max-ctx 1048576 --dflash2 qwen4-dflash2.pack \
  --prompt-file p6500.txt --max-new 34 --spec 32 --spec-m 5 --ids-only
```

Results (3090 24 GB, DFlash2 m5):

| Prompt | Context | Prefill | Spec decode | Notes |
| --- | ---: | ---: | ---: | --- |
| p512 (560) | 8192 | 3.75–3.85k tok/s | 294–301 tok/s | accept 25/28 (89%) |
| p1400 (1610) | 8192 | 5.0–5.2k tok/s | 261–279 tok/s | |
| p3300 (3500) | 8192 | ~5.0–5.1k tok/s | 227–237 tok/s | |
| p6500 (7000) | 8192 | ~5.0k tok/s | 219–227 tok/s | |
| p6500 (7001) | 1M stream | 4.55–4.61k tok/s | 88–95 tok/s | |
| p32k (35005) | 1M stream | 4.08–4.19k tok/s | 114–118 tok/s | |
| p100k (105015) | 1M stream | 3.24–3.56k tok/s | 94–96 tok/s | indexer scoring optimized |
| p300k (315045) | 1M stream | ~2.06k tok/s | ~79 tok/s | |

Note: speed and accept depend on prompt text (repeated text gives 20–40% accept, regular text higher).
