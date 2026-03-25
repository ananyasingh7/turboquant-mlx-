# turboquant-mlx

Math-first MLX implementations of QJL, PolarQuant, and TurboQuant for KV-cache compression on Apple Silicon.

## Docs

- [Project brief](/Users/ananyasingh/turboquant-mlx-/docs/PROJECT_BRIEF.md)
- [Algorithms](/Users/ananyasingh/turboquant-mlx-/docs/ALGORITHMS.md)
- [Architecture](/Users/ananyasingh/turboquant-mlx-/docs/ARCHITECTURE.md)
- [Milestones](/Users/ananyasingh/turboquant-mlx-/docs/MILESTONES.md)
- [Benchmarks spec](/Users/ananyasingh/turboquant-mlx-/docs/BENCHMARKS.md)
- [Implementation plan](/Users/ananyasingh/turboquant-mlx-/docs/plan.md)

## What is implemented

- `scripts/verify_math.py`: synthetic verification gate for QJL, PolarQuant, and TurboQuant math
- `src/turboquant/`: core quantization modules, cache classes, and a Llama attention patch
- `benchmarks/run_all.py`: paired before/after benchmark runner against `mlx-lm` baselines
- `tests/`: unit coverage for bit packing, preconditioning, QJL, PolarQuant, TurboQuant, caches, and the Llama patch

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install -e . --no-build-isolation
python -m pip install pytest mypy
```

## Verify math first

```bash
.venv/bin/python scripts/verify_math.py
```

Expected output:

```text
PASS: QJL unbiasedness
PASS: QJL distortion trend
PASS: Polar round-trip and angle sanity
PASS: Turbo stage-1 MSE trend and combined unbiasedness
```

## Run tests

```bash
.venv/bin/pytest -q tests
```

## Before/after benchmark

```bash
.venv/bin/python benchmarks/run_all.py \
  --model mlx-community/Llama-3.2-3B-Instruct-4bit \
  --max-tokens 32
```

`run_all.py` compares:

- baseline `KVCache`
- baseline `QuantizedKVCache`
- `PolarKVCache`
- `QJLCache`
- `TurboCache`

and reports peak memory, resident cache size, temporary peak-over-resident memory, and decode throughput deltas.

## Benchmark runs

These were run locally on March 24, 2026 against `mlx-community/Llama-3.2-3B-Instruct-4bit`.

### `--max-tokens 8`

| method | peak_bytes | decode_tok_per_sec | resident_bytes |
|---|---:|---:|---:|
| baseline | 1864007376 | 47.50 | 2523136 |
| quantized_baseline | 1833603114 | 60.12 | 709632 |
| polar | 1888566772 | 27.15 | 1971200 |
| qjl | 1981079160 | 31.22 | 2217600 |
| turbo | 1950956836 | 40.26 | 2227456 |

Saved result: [2026-03-24_22-29-05.json](/Users/ananyasingh/turboquant-mlx-/benchmarks/results/2026-03-24_22-29-05.json)

### `--max-tokens 32`

| method | peak_bytes | decode_tok_per_sec | resident_bytes |
|---|---:|---:|---:|
| baseline | 1864010516 | 105.89 | 5275648 |
| quantized_baseline | 1833603114 | 107.99 | 1483776 |
| polar | 1891670456 | 36.80 | 4121600 |
| qjl | 1997831016 | 81.10 | 4636800 |
| turbo | 1956601876 | 76.20 | 4657408 |

Saved result: [2026-03-24_22-29-21.json](/Users/ananyasingh/turboquant-mlx-/benchmarks/results/2026-03-24_22-29-21.json)

`resident_bytes` is the most useful compression signal in the current harness. `peak_bytes` still includes model/runtime memory, so it is less sensitive to cache compression alone.
