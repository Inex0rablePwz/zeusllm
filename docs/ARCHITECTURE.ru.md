[English](ARCHITECTURE.md) | **Русский**

# ZeusLLM — архитектура

## Принципы

1. **Технологическая база.** Ядро и CUDA-движок на C++20 и CUDA; используются открытые стандарты форматов (GGUF, BPE, блочные квантованные форматы).
2. **Ampere-first (sm_86).** Целевое железо — RTX 3090 24 GiB (один GPU); используются fp16/bf16/int8 tensor cores (`mma.sync`), dp4a, cp.async, CUDA graphs.
3. **GGUF как есть.** Веса читаются из GGUF без переупаковки; квантованные тензоры декодируются на лету, часть весов держится в TMat Q8.
4. **Измеримость.** Каждое изменение проверяется на совпадение жадного выхода (`--batch-test`, ids parity) и замерами prefill/decode (`BENCHMARKS.ru.md`).

## Ядро (`zeus_core`)

| Модуль | Описание |
| --- | --- |
| `include/zeus/gguf.hpp`, `src/gguf.cpp` | GGUF v1–v3: mmap, шарды, KV-метаданные, таблица тензоров, проверка границ. |
| `include/zeus/tokenizer.hpp`, `src/tokenizer.cpp` | Byte-level BPE Qwen/GPT-2: словарь/мерджи из GGUF, encode/decode. |
| `include/zeus/quant.hpp`, `src/quant.cpp` | Декодеры F32/F16/BF16/Q8_0/Q4_0/Q4_K/Q6_K/IQ* → fp32 (эталон и таблицы). |
| `include/zeus/model.hpp`, `src/model.cpp` | Парсинг конфигурации `qwen4exp`, загрузка тензоров, CPU-эталоны. |
| `tools/zeus-gguf`, `zeus-tokenize`, `zeus-cli` | Инспектор GGUF, токенизатор, простой CPU-CLI. |

## CUDA-движок (`zeus_cuda`)

- **`qwen4_runner.cu`** — `Qwen4Runner`: загрузка весов, пулы состояний, forward одного токена / батча / prefill-чанка, спекулятивная верификация и rollback, DFlash2-интеграция, KV-менеджмент.
- **Веса и GEMV/GEMM**: TMat Q8 (`tmat.cu`, `qfast.cu`), dense dp4a (`gemm_q.cu`), fp16 TC prefill (`prefill_f16.cu`, `prefill_kernels.cu`), MoE (`moe_fast.cu` + grouped prefill), GDN (`prefill_gdn.cu`, fused decode), hyper-connections (`hc.cu`), DFlash2 (`dflash2.cu`).
- **QSA (full attention)**: 10 слоёв; indexer 4×128, блок 4 токена, top-k 2048 ячеек. Реализованы:
  - q8/q4 KV-кэш (per-32 block, отдельные плоскости кодов/скейлов; fp32 для `max_ctx ≤ 8192`);
  - GPU-отбор ячеек: радикс-порог по скорам пулов + компактный отсортированный список + хвост;
  - prefill sparse attention `qsa_attn_sparse2` (2 токена/блок, union выбранных ячеек) и dense префикс ≤2048 токенов через fp16-зеркало;
  - KV streaming для больших `max_ctx`.
- **DFlash2**: загрузчик `DF2P v1` (Q4_0→TMat Q8, BF16 selector codebooks), 5-слойный блок, GQA 16q/2kv hd128 с SWA, selector-lattice top-16/rank-256, CUDA graph блока и `context_add`, захват taps слоёв [19,23,27,31,35].

## KV streaming (полный контекст до 1M)

- Страница = 4 токена = один indexer-блок. Авторитетная копия K/V всех QSA-слоёв (10 trunk + MTP) — в pinned mapped host RAM (identity layout, q8/q4).
- В VRAM — пул резидентных слотов (по умолчанию 81920 ячеек/слой = 20480 блоков, ~0.96 GiB на 11 слоёв).
- `page_table[block]` = слот или −1 (residency map). Перед attention `kv_stream_resolve_kernel`:
  1. epoch-метки используемых слотов;
  2. захват отсутствующих блоков (`-1 → -2`) и список промахов;
  3. CLOCK-выбор жертв, не трогая используемые в этом вызове слоты;
  4. `kv_stream_copy_kernel` копирует промахи host→VRAM (zero-copy чтение pinned-памяти).
- Запись нового токена всегда идёт в host-копию и в VRAM-слот, если блок резидентен; слоты не устаревают.
- Prefill: staging-пул одного слоя в VRAM; H2D-префикс слоя запускается на `stream2_` (prefetch следующего QSA-слоя сразу после attention текущего), chunk D2H — на основном потоке; синхронизация через события.
- Indexer-пул — точный fp32 (64 MiB на слой при 1M); `idx_raw` ring 4096, `d_h_hist` ring 1024, fp16-зеркало KV cap 4096.

## Спекулятивный декод

- **DFlash2** (`--dflash2 --spec 32 --spec-m 5`): драфтер строит до 4 черновиков за шаг, verify-батч M=5 проверяет якорь + черновики; состояния GDN/PLE сохраняются в снапшотах для rollback (`ZEUS_SNAP_ROWS = spec_m`).
- **MTP** (`draft_step` по `blk.40` + `nextn.*`): используется для коротких промптов (<128 токенов) или при недоступном DFlash2.
- Для коротких/средних промптов достигнуто ~300 tok/s (p512, accept 89%); на длинном контексте скорость определяется indexer/attention и составляет 80–120 tok/s.

## Движок Glimmer (`zeus-glimmer`)

`GlimmerRunner` реализует `muse-glimmer`: 52 слоя, pre/post RMSNorm подблоки, gated GQA 32/2 с head dim 128,
слои со скользящим окном 2048 (`i%4!=3`, RoPE на Q/K) и глобальные NoPE-слои (`i%4==3`), SwiGLU, масштаб логитов
и softcap. Линейные веса один раз конвертируются при загрузке в strip-плитки `Q5G32` (полосы по 8 строк × блоки
256 колонок: 5-битные коды в доп. коде, 8-битные целочисленные множители на 32-группу, fp32-масштаб блока);
INT8-ядра `mma.m16n8k32` работают на prefill/verify, `dp4a` — на T=1 decode. Attention квантует Q/K на голову 128
элементов и хранит V как де-квантованный float; скалярные произведения считаются через `dp4a`/`redux.sync.add`,
gating повторяет точки BF16-округления. Чат-шаблоны рендерит интерпретатор подмножества Jinja2 (`src/jinja.cpp`);
`--encode-chat` проверяет ids.

`GlimmerDraft` загружает GGUF `dflash` (5 слоёв, 8 KV-голов, SWA 2048, динамическая 2-tap свёртка, bigram-селектор
с codebook ранга 256 и top-16 кандидатов) и использует target-тапы слоёв `[1,13,25,37,49]`. `--draft-gguf` включает
16-токенные спекулятивные раунды с жадным принятием; эмбеддинги драфтера подаются из host-памяти на раунд.

## Ограничения

- Поддерживается архитектура `qwen4exp` (Qwen4-35B-A3B) и sm_86; сервер и API — вне репозитория.
- Один активный запрос; батчинг — только верификация spec-декода.
- Indexer-скоринг prefill O(N²) по контексту; ускорение — через TC/int8-shadow пула.
