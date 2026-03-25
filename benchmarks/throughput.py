from __future__ import annotations

import argparse

from benchmarks.run_all import _measure_generation
from mlx_lm import load


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/Llama-3.2-3B-Instruct-4bit")
    parser.add_argument("--prompt", default="Explain the tradeoff between throughput and memory in KV cache compression.")
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()

    model, tokenizer = load(args.model)
    for method in ("baseline", "quantized_baseline", "polar", "qjl", "turbo"):
        result = _measure_generation(model, tokenizer, args.prompt, method, args.max_tokens)
        print(method, f"{result['decode_tok_per_sec']:.2f} tok/s", f"peak={result['peak_bytes']}")


if __name__ == "__main__":
    main()
