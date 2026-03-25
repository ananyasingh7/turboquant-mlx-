from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.run_all import _measure_generation
from mlx_lm import load


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/Llama-3.2-3B-Instruct-4bit")
    parser.add_argument("--prompt", default="Describe how unbiased inner-product estimators help QJL.")
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    model, tokenizer = load(args.model)
    results = {}
    for method in ("baseline", "quantized_baseline", "polar", "qjl", "turbo"):
        results[method] = _measure_generation(model, tokenizer, args.prompt, method, args.max_tokens)
        print(method, results[method]["text_preview"])

    output = Path("benchmarks/generation_quality.json")
    output.write_text(json.dumps(results, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
