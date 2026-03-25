from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.run_all import _measure_generation
from mlx_lm import load


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/Llama-3.2-3B-Instruct-4bit")
    parser.add_argument("--context-lengths", default="256,512,1024")
    args = parser.parse_args()

    model, tokenizer = load(args.model)
    results = []
    for context in [int(v) for v in args.context_lengths.split(",")]:
        prompt = "x " * context
        for method in ("baseline", "quantized_baseline", "polar", "qjl", "turbo"):
            measured = _measure_generation(model, tokenizer, prompt, method, max_tokens=16)
            results.append({"context": context, "method": method, **measured})
            print(context, method, measured["peak_bytes"], measured["resident_bytes"])

    output = Path("benchmarks/memory_profile.json")
    output.write_text(json.dumps(results, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
