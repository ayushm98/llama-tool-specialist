"""
Berkeley Function Calling Leaderboard (BFCL) evaluation.
"""

import json
from typing import Dict, List, Any, Optional, Callable
from datasets import load_dataset
from tqdm import tqdm
import time

from .metrics import FunctionCallingMetrics, LatencyMetrics


class BFCLBenchmark:
    """Evaluate model on Berkeley Function Calling Leaderboard."""

    def __init__(
        self,
        model_inference_fn: Callable[[str, List[Dict]], str],
        cache_dir: Optional[str] = None
    ):
        """
        Initialize BFCL benchmark.

        Args:
            model_inference_fn: Function that takes (query, functions) and returns prediction
            cache_dir: Cache directory for dataset
        """
        self.model_inference_fn = model_inference_fn
        self.cache_dir = cache_dir
        self.metrics = FunctionCallingMetrics()
        self.latency_metrics = LatencyMetrics()

    def load_dataset(self, split: str = "train") -> Any:
        """Load BFCL dataset."""
        print("Loading BFCL dataset...")
        dataset = load_dataset(
            "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
            split=split,
            cache_dir=self.cache_dir
        )
        print(f"Loaded {len(dataset)} examples")
        return dataset

    def format_bfcl_example(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """
        Format BFCL example for evaluation.

        Args:
            example: BFCL dataset example

        Returns:
            Formatted example with query and functions
        """
        # BFCL format varies, this is a simplified version
        return {
            'query': example.get('question', example.get('query', '')),
            'functions': example.get('function', []),
            'ground_truth': example.get('answers', {})
        }

    def evaluate_example(
        self,
        query: str,
        functions: List[Dict[str, Any]],
        ground_truth: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Evaluate a single example.

        Args:
            query: User query
            functions: Available functions
            ground_truth: Ground truth function call

        Returns:
            Dictionary with prediction and metrics
        """
        # Measure inference time
        start_time = time.time()
        prediction = self.model_inference_fn(query, functions)
        latency_ms = (time.time() - start_time) * 1000

        # Update metrics
        no_function_needed = ground_truth is None or ground_truth.get('name') == 'none'
        self.metrics.update(prediction, ground_truth or {}, no_function_needed)
        self.latency_metrics.add(latency_ms)

        return {
            'query': query,
            'prediction': prediction,
            'ground_truth': ground_truth,
            'latency_ms': latency_ms
        }

    def evaluate(
        self,
        max_examples: Optional[int] = None,
        split: str = "train"
    ) -> Dict[str, Any]:
        """
        Run full BFCL evaluation.

        Args:
            max_examples: Maximum number of examples to evaluate (None for all)
            split: Dataset split to use

        Returns:
            Dictionary with evaluation results
        """
        print("\n" + "=" * 60)
        print("Berkeley Function Calling Leaderboard Evaluation")
        print("=" * 60)

        # Load dataset
        dataset = self.load_dataset(split)

        # Limit examples if specified
        if max_examples:
            dataset = dataset.select(range(min(max_examples, len(dataset))))
            print(f"Evaluating on {len(dataset)} examples (limited)")

        # Reset metrics
        self.metrics.reset()
        self.latency_metrics = LatencyMetrics()

        # Evaluate each example
        results = []
        for example in tqdm(dataset, desc="Evaluating"):
            formatted = self.format_bfcl_example(example)

            result = self.evaluate_example(
                query=formatted['query'],
                functions=formatted['functions'],
                ground_truth=formatted['ground_truth']
            )

            results.append(result)

        # Compute metrics
        metrics = self.metrics.compute()
        latency_stats = self.latency_metrics.compute()

        # Print summary
        self.metrics.print_summary()
        self.latency_metrics.print_summary()

        # Calculate cost estimate (based on latency and cloud pricing)
        avg_latency_s = latency_stats['mean_latency_ms'] / 1000
        # Assume $1.10/hr for A100 (Lambda Labs pricing)
        cost_per_call = (avg_latency_s / 3600) * 1.10

        print("\n" + "=" * 60)
        print("Cost Analysis")
        print("=" * 60)
        print(f"Estimated cost per call: ${cost_per_call:.6f}")
        print(f"Cost per 1K calls: ${cost_per_call * 1000:.4f}")
        print(f"GPT-4 Turbo cost per call: ~$0.011")
        print(f"Cost reduction: {(1 - cost_per_call / 0.011) * 100:.1f}%")
        print("=" * 60)

        return {
            'metrics': metrics,
            'latency_stats': latency_stats,
            'cost_per_call': cost_per_call,
            'results': results,
            'total_examples': len(results)
        }

    def save_results(self, results: Dict[str, Any], output_path: str):
        """Save evaluation results to JSON file."""
        # Remove detailed results to save space
        save_data = {
            'metrics': results['metrics'],
            'latency_stats': results['latency_stats'],
            'cost_per_call': results['cost_per_call'],
            'total_examples': results['total_examples']
        }

        with open(output_path, 'w') as f:
            json.dump(save_data, f, indent=2)

        print(f"\n✓ Results saved to {output_path}")


def create_inference_function(model, tokenizer, max_new_tokens: int = 512):
    """
    Create an inference function for BFCL evaluation.

    Args:
        model: Loaded model
        tokenizer: Model tokenizer
        max_new_tokens: Maximum tokens to generate

    Returns:
        Inference function
    """
    def inference_fn(query: str, functions: List[Dict[str, Any]]) -> str:
        """Run inference on a query with available functions."""
        from ..data.formatters import Llama31ChatFormatter

        # Format input
        formatter = Llama31ChatFormatter()
        formatted_input = formatter.create_chat_message(
            user_message=query,
            functions=functions,
            assistant_response="",
            function_call=None
        )

        # Tokenize
        inputs = tokenizer(
            formatted_input,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(model.device)

        # Generate
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,  # Low temperature for consistency
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

        # Decode
        prediction = tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )

        return prediction.strip()

    return inference_fn
