#!/usr/bin/env python3
"""
Evaluate trained Llama-Tool-Specialist model on BFCL benchmark.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from unsloth import FastLanguageModel

from src.evaluation.benchmarks import BFCLBenchmark, create_inference_function


def load_model(model_path: str, max_seq_length: int = 2048):
    """
    Load trained model.

    Args:
        model_path: Path to model directory
        max_seq_length: Maximum sequence length

    Returns:
        tuple: (model, tokenizer)
    """
    print(f"Loading model from {model_path}...")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    # Set to evaluation mode
    FastLanguageModel.for_inference(model)

    print("✓ Model loaded successfully")

    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Evaluate Llama-Tool-Specialist model")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to trained model directory"
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="bfcl",
        choices=["bfcl"],
        help="Benchmark to run"
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="Maximum number of examples to evaluate (default: all)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_results.json",
        help="Output file for results"
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum tokens to generate"
    )

    args = parser.parse_args()

    # Check if model exists
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"✗ Model path does not exist: {model_path}", file=sys.stderr)
        sys.exit(1)

    print("\n" + "=" * 60)
    print("Llama-Tool-Specialist Evaluation")
    print("=" * 60)
    print(f"Model: {args.model_path}")
    print(f"Benchmark: {args.benchmark}")
    print(f"Max examples: {args.max_examples or 'All'}")

    # Load model
    model, tokenizer = load_model(args.model_path)

    # Create inference function
    inference_fn = create_inference_function(
        model,
        tokenizer,
        max_new_tokens=args.max_new_tokens
    )

    # Run benchmark
    if args.benchmark == "bfcl":
        benchmark = BFCLBenchmark(
            model_inference_fn=inference_fn,
            cache_dir="data/.cache"
        )

        results = benchmark.evaluate(max_examples=args.max_examples)

        # Save results
        output_path = Path(args.output)
        benchmark.save_results(results, str(output_path))

        # Print final summary
        print("\n" + "=" * 60)
        print("Evaluation Complete!")
        print("=" * 60)
        print(f"BFCL Accuracy: {results['metrics']['exact_match_accuracy']:.2%}")
        print(f"Function Name Accuracy: {results['metrics']['function_name_accuracy']:.2%}")
        print(f"JSON Validity: {results['metrics']['json_validity_rate']:.2%}")
        print(f"Mean Latency: {results['latency_stats']['mean_latency_ms']:.2f} ms")
        print(f"Cost per call: ${results['cost_per_call']:.6f}")
        print("=" * 60)

    else:
        print(f"✗ Unknown benchmark: {args.benchmark}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
