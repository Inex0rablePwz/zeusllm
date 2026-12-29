[English](README.md) | **Русский**

# ZeusLLM

**CUDA-движок инференса для Qwen4-35B-A3B (`qwen4exp`) на NVIDIA Ampere (sm_86 / RTX 3090 24 GiB).**
C++20 + CUDA: GGUF-стек, byte-level BPE-токенизатор, CUDA-ядра и спекулятивный декодер DFlash2.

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

## Ключевые особенности

- **Полный контекст 1 048 576 токенов на одной RTX 3090 24 ГБ.**
  Квантованный q8/q4 KV-кэш + KV streaming: авторитетная копия K/V в pinned host RAM, в VRAM — пул резидентных страниц (страница = 4 токена = indexer-блок), residency-map `page_table`, GPU-resolve с CLOCK-вытеснением и zero-copy копированием промахов. Prefill-стриминг использует staging одного слоя и DMA-префетч следующего QSA-слоя. На `max_ctx=1M` с DFlash2: 11.69 GiB pinned RAM, 1.8–2.8 GiB свободной VRAM после `pf_init`.
- **QSA без фиксированного лимита контекста.** GPU-отбор ячеек: радикс-порог по пулам + компактный отсортированный список + хвост; dense-путь только для первых ~2K токенов, далее top-2048 ячеек (512 блоков).
- **DFlash2-спекулятивный декод.** Драфтер `DF2P v1`: 5-слойный блок, selector lattice, CUDA graph блока и verify; ~300 tok/s на p512 (accept 89%). Для коротких промптов — автоматический MTP-фолбэк.
- **Производительность под sm_86.** TMat Q8 GEMV/GEMM, dense dp4a, fp16 tensor-core prefill, fused GDN/HC/QSA/MoE, батчевый verify, CUDA graphs, адаптивные prefill-чанки и бюджеты буферов.
- **Полный стек.** GGUF v1–v3 (mmap, шарды, все типы KV), byte-level BPE Qwen/GPT-2, декодеры квантов, CTest-тесты, CLI-утилиты. Без внешних рантайм-зависимостей.
- **Проверяемость.** Бит-в-бит parity-тесты (`--batch-test`, stream vs resident), журнал замеров и протокол тестирования в `docs/`.

## Результаты

RTX 3090 24 GiB, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, greedy. DFlash2 `--spec 32 --spec-m 5`; accept зависит от промпта. Полный протокол — [`docs/BENCHMARKS.ru.md`](docs/BENCHMARKS.ru.md), [`docs/TESTS.ru.md`](docs/TESTS.ru.md).

<div align="center">
  <img src="assets/benchmarks.svg" alt="ZeusLLM benchmarks: decode and prefill throughput" width="100%">
</div>

| Режим | Контекст | Prefill | Decode | Примечание |
| --- | ---: | ---: | ---: | --- |
| p512 (560 ток.) | 8192 | 3.7–3.9k tok/s | **295–301 tok/s** | accept 25/28 (89%), verify 13.3–13.4 мс |
| p1400 (1610 ток.) | 8192 | 5.0–5.2k tok/s | 261–279 tok/s | |
| p3300 (3500 ток.) | 8192 | ~5.0k tok/s | 227–237 tok/s | |
| p6500 (7000 ток.) | 8192 | ~5.0k tok/s | 219–227 tok/s | |
| p6500 (7001 ток.) | 1M stream | **4.6k tok/s** | 88–95 tok/s | q8 KV streaming |
| p32k (35k ток.) | 1M stream | ~4.1k tok/s | 114–118 tok/s | ids = resident |
| p100k (105k ток.) | 1M stream | 3.5–3.6k tok/s | 94–96 tok/s | ids бит-в-бит = resident |
| p300k (315k ток.) | 1M stream | ~2.1k tok/s | ~79 tok/s | q8 KV streaming |

## Сравнение

RTX 3090 24 GB, Qwen4-35B-A3B GSQ-RCO IQ3_XXS, greedy. Условия замеров различаются (см. примечания).

<div align="center">
  <img src="assets/comparison.svg" alt="ZeusLLM, Strata и llama.cpp на RTX 3090" width="100%">
</div>

| Метрика | ZeusLLM | Strata | llama.cpp |
| --- | --- | --- | --- |
| Prefill p6500 (7k токенов) | **5.04k tok/s** (1388 мс) | 4.65k tok/s (production-конфиг, промпт 6.48k) | 3.06k tok/s (сборка b308, CUDA defaults) |
| Prefill p512 (560 токенов) | 3.3–3.8k tok/s | 3.32k tok/s (промпт 1.38k) | 0.83–1.08k tok/s |
| Decode plain (p512) | 106 tok/s | отдельно не измерялся | 119 tok/s |
| Decode speculative (p512) | **300 tok/s** (DFlash2 m5, accept 89%) | ~200 tok/s (production spec-конфиг) | не измерялся |
| Полный контекст 1M на одной 24 ГБ | **Да**: q8 KV streaming; 11.69 GiB pinned host KV, 1.8–2.8 GiB свободно во VRAM; p100k 3.56k prefill / 96 decode | Документировано на 3×V100: 2.9k tok/s при чтении 560k новых токенов, 110 tok/s decode, 3.09 GiB pinned K/V | Не измерялось; fp16 KV на 1M ≈ 40 GiB > 24 ГБ |
| Greedy-совпадение на том же GGUF | совпадает с эталоном: `11751 13 561 6511` | — | совпадает с эталоном: `11751 13 561 6511` |

Примечания:
- ZeusLLM: этот репозиторий; DFlash2 `--spec 32 --spec-m 5`, q8 KV streaming для 1M.
- Strata: production-конфиг, замер на той же RTX 3090 (тот же алиас модели); цифры 1M опубликованы для конфигурации 3×V100, а не одной 3090.
- llama.cpp: сборка `b308-72a780e`, CUDA backend, `ngl 99`, defaults; контекст 1M не тестировался.

## Сборка

Требования: Linux, CMake ≥ 3.24, компилятор C++20; для CUDA — CUDA 12.x и GPU sm_86 (RTX 3090/3080/3060).

```bash
# ядро, CLI-утилиты и unit-тесты
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# CUDA-движок (zeus-gpu + бенчмарки ядер)
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DZEUS_BUILD_CUDA=ON
cmake --build build-cuda --target zeus-gpu -j8
```

Также доступны `CMakePresets.json` (`cmake --preset cuda && cmake --build --preset cuda`) и `./scripts/build_cuda.sh`.

## Модели

Веса в репозиторий не входят. Нужны:
1. GGUF Qwen4-35B-A3B GSQ-RCO IQ3_XXS (2 шарда).
2. Опционально `qwen4-dflash2.pack` для DFlash2 (передаётся через `--dflash2 /path/to/qwen4-dflash2.pack` или `ZEUS_DFLASH2`/`ZEUS_DF2_PACK`).
3. MTP-блок `blk.40` / `nextn.*` внутри GGUF — для MTP-фолбэка коротких промптов.

## Запуск

```bash
# генерация; контекст по умолчанию 8192 (--max-ctx 0 = context_length модели)
./build-cuda/zeus-gpu model.gguf --prompt "Привет!" --max-new 64

# DFlash2-декод
./build-cuda/zeus-gpu model.gguf \
  --prompt-file prompt.txt --max-new 128 \
  --dflash2 qwen4-dflash2.pack --spec 32 --spec-m 5

# полный контекст до 1M (автоматически включает KV streaming)
./build-cuda/zeus-gpu model.gguf \
  --prompt-file long.txt --max-new 32 \
  --max-ctx 1048576 --dflash2 qwen4-dflash2.pack --spec 32 --spec-m 5

# parity-проверка batched forward
./build-cuda/zeus-gpu model.gguf --tokens "9707 11 13 4872 78" --batch-test 5
```

### Ключи `zeus-gpu`

| Ключ | Описание |
| --- | --- |
| `--prompt`, `--prompt-file` | промпт строкой или из файла |
| `--tokens "id id ..."` | промпт token id |
| `--max-new N` | число генерируемых токенов (в spec-режиме — `--spec N`) |
| `--max-ctx N` | размер контекста; `0` — `context_length` из GGUF (1 048 576) |
| `--dflash2 [path]` | включить DFlash2-драфтер |
| `--spec N`, `--spec-m M` | спекулятивная генерация, окно M (2..8) |
| `--batch-test M` | сверить batched forward с последовательным (`MATCH`) |
| `--ids-only` | вывод только token id |
| `--pf-test`, `--mtp-test` | встроенные проверки prefill/MTP |

### Переменные окружения

| Переменная | Назначение |
| --- | --- |
| `ZEUS_DFLASH2`, `ZEUS_DF2_PACK` | путь к DFlash2 pack |
| `ZEUS_DF2_MIN_PROMPT` | порог промпта для DFlash2 (128 ток.; короче — MTP) |
| `ZEUS_KV_Q8` / `ZEUS_KV_Q4` / `ZEUS_KV_FP32` | формат KV |
| `ZEUS_KV_STREAM=1` / `ZEUS_KV_NO_STREAM=1` | форсировать/запретить KV streaming |
| `ZEUS_KV_RESIDENT=N` | резидентных ячеек VRAM на QSA-слой (по умолчанию 81920) |
| `ZEUS_KV_DEBUG=1` | debug KV-режима и памяти |
| `ZEUS_PREFILL_T=N` | размер prefill-чанка (адаптивно 256/512/1024/2048) |
| `ZEUS_PF_PROF=1`, `ZEUS_PF_VERBOSE=1` | профиль фаз prefill |
| `ZEUS_SNAP_ROWS=N` | строки GDN-снапшотов для rollback |

## Muse Glimmer 1.5 30B (`zeus-glimmer`)

`zeus-glimmer` запускает GGUF `muse-glimmer` (52 слоя, GQA 32 Q / 2 KV, скользящее окно 2048 на `i%4!=3`,
глобальные слои без RoPE на `i%4==3`, gated attention, SwiGLU, softcap) вместе с драфтером `dflash`.

- Веса при загрузке конвертируются в плиточный strip-формат (`Q5G32`: 5-битные коды, целочисленный множитель
  на 32-группу и fp32-масштаб блока) и считаются INT8-ядрами `mma.m16n8k32` (prefill/verify) и `dp4a` (decode).
- Attention квантует Q/K/V на голову из 128 элементов; V хранится как де-квантованный float, скалярные
  произведения Q/K считаются через `dp4a`, gated-выход повторяет точки BF16-округления модели.
- Чат-шаблоны рендерит интерпретатор подмножества Jinja2 (`src/jinja.cpp`, `trim_blocks`/`lstrip_blocks`),
  токенизатор поддерживает `llama4` pre-tokenizer (группировку цифр и сокращения), `--encode-chat` печатает ids.
- DFlash-драфтер (`--draft-gguf`): 5 слоёв, SWA-окно 2048, динамические 2-tap свёртки, bigram-селектор,
  target-тапы слоёв `[1,13,25,37,49]`; спекулятивный раунд проверяет 16 токенов за один проход target.

```bash
# чат с Jinja-шаблоном модели
./build-cuda/zeus-glimmer Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf \
  --prompt "What is 37 times 19? Answer in digits only." --chat \
  --reasoning-effort low --current-date 2026-12-29 --max-new 64

# утилиты: ids шаблона / спекулятивный декод с драфтером
./build-cuda/zeus-glimmer M.gguf --encode-chat --prompt "..." --chat
./build-cuda/zeus-glimmer M.gguf --draft-gguf dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --prompt "..." --chat --max-new 64 --ids-only
```

RTX 3090 24 GiB, target IQ3_S + DFlash Q4_K, greedy (промпт 165 токенов, ответ 46 токенов, 5 раундов, tau 9.2):
prefill ~1.1k tok/s (145 мс на p165; 1.33k tok/s на p512), спекулятивный декод 211 tok/s (verify 34 мс/раунд, propose 9.6 мс/раунд), ids
совпадают с референсным раннером; target-only декод ~28 tok/s. VRAM ~19.4 GiB с драфтером (эмбеддинги
токенов для драфтера читаются из host-памяти на каждый раунд).

## Тесты и проверка

```bash
# unit-тесты (GGUF, токенизатор, кванты)
ctest --test-dir build --output-on-failure

# batched == sequential
./build-cuda/zeus-gpu model.gguf --tokens "9707 11 13 4872 78" --batch-test 5
# -> batch preds: 10417 220 695 1079 13 MATCH

# stream q8/q4 == resident (16k, форсированный streaming)
ZEUS_KV_STREAM=1 ./build-cuda/zeus-gpu model.gguf --max-ctx 16384 \
  --tokens "9707 11 13 4872 78" --batch-test 5
ZEUS_KV_STREAM=1 ZEUS_KV_Q4=1 ./build-cuda/zeus-gpu model.gguf --max-ctx 16384 \
  --tokens "9707 11 13 4872 78" --batch-test 5

# 1M streaming + профиль prefill
ZEUS_KV_DEBUG=1 ZEUS_PF_PROF=1 ./build-cuda/zeus-gpu model.gguf \
  --max-ctx 1048576 --dflash2 qwen4-dflash2.pack \
  --prompt-file p100k.txt --max-new 34 --spec 32 --spec-m 5 --ids-only
```

Последние результаты: CTest — проходят; `--batch-test 5` — `MATCH` (fp32 8192, q8/q4 stream 16384); stream vs resident ids — бит-в-бит (16k, 35k, 105k); p512 DFlash2 — 294–301 tok/s (accept 89%, verify 13.3–13.4 мс); p100k на 1M — prefill 3.56k tok/s, spec 96 tok/s, ids = resident. Детали — [`docs/TESTS.ru.md`](docs/TESTS.ru.md).

## Архитектура

- **`zeus_core`**: GGUF-ридер, токенизатор, семантика квантов, CPU-эталоны.
- **`zeus_cuda`**: ядра sm_86 и `Qwen4Runner` — GDN (fused conv/state), QSA (indexer, q8/q4 KV, streaming-resolve, sparse2 attention), hyper-connections, PLE, MoE top-8 + shared, батчевый verify со снапшотами и rollback, DFlash2-драфтер.
- **KV streaming**: страница = 4 токена; в VRAM только резидентные страницы, `page_table` — residency map; `kv_stream_resolve_kernel` обновляет epoch-метки, захватывает промахи, выбирает жертвы CLOCK-проходом; `kv_stream_copy_kernel` копирует host→VRAM (zero-copy). Запись токена — в host и в VRAM-слот, если блок резидентен.
- **Prefill**: чанки до 2048 токенов, fp16 TC GEMM, TMat Q8, fused Q/K/V, адаптивные `pf_scores` и Tmax; staging одного слоя с H2D-префетчем следующего QSA-слоя на `stream2_`.

<div align="center">
  <img src="assets/architecture.svg" alt="ZeusLLM architecture" width="100%">
</div>

<div align="center">
  <img src="assets/kv_streaming.svg" alt="KV streaming pipeline" width="100%">
</div>

Подробнее: [`docs/ARCHITECTURE.ru.md`](docs/ARCHITECTURE.ru.md).

## Документация

| Документ | Содержание |
| --- | --- |
| [`docs/ARCHITECTURE.ru.md`](docs/ARCHITECTURE.ru.md) | архитектура ядра и CUDA-движка, QSA, KV streaming, DFlash2 |
| [`docs/TESTS.ru.md`](docs/TESTS.ru.md) | протокол тестирования: unit-тесты, parity, бенчмарки, ожидаемые результаты |
| [`docs/BENCHMARKS.ru.md`](docs/BENCHMARKS.ru.md) | методика и таблицы замеров prefill/decode/памяти |
| [`docs/PLAN.ru.md`](docs/PLAN.ru.md) | статус и дальнейшие шаги |

## Структура репозитория

```
include/zeus/   заголовки ядра и CUDA-раннера
src/            ядро: GGUF, tokenizer, quant, model
src/cuda/       CUDA-ядра, Qwen4Runner, DFlash2, prefill
tools/          zeus-gpu, zeus-glimmer, zeus-gguf, zeus-tokenize, бенчмарки ядер
tests/          unit-тесты (CTest)
scripts/        build_cuda.sh, sync_to_host.sh
docs/           архитектура, тесты, замеры, план
```

## Ограничения

- Поддерживаются `qwen4exp` (Qwen4-35B-A3B, `zeus-gpu`) и `muse-glimmer` (Muse Glimmer 1.5 30B, `zeus-glimmer`, опционально DFlash-драфтер) на sm_86; HTTP-сервер/API пока не входит.
- Один активный запрос; батчинг используется для спекулятивной верификации.
- На длинном контексте prefill 2–4.6k tok/s: indexer-скоринг QSA квадратичен по контексту (его доля ~25% времени чанка на 100k); следующий шаг — block-scores на tensor cores / квантованном shadow пула.

## Лицензия

MIT — см. [`LICENSE`](LICENSE).
