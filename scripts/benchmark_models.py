#!/usr/bin/env python3
"""
Benchmark multiple LLMs on function calling tasks.
Compares GPT-3.5, GPT-4, and optionally open-source models.
"""

import os
import json
import time
import argparse
from typing import List, Dict, Any, Optional
from datetime import datetime
import openai
from tqdm import tqdm

# Add parent directory to path
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import FunctionCallingMetrics, LatencyMetrics


class FunctionCallingBenchmark:
    """Benchmark framework for function calling models."""

    def __init__(self, api_key: Optional[str] = None):
        """Initialize benchmark with API key."""
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if self.api_key:
            openai.api_key = self.api_key

        self.test_cases = self._create_test_suite()

    def _create_test_suite(self) -> List[Dict[str, Any]]:
        """Create a comprehensive test suite for function calling."""
        return [
            # Simple function call
            {
                "query": "What's the weather like in San Francisco?",
                "functions": [
                    {
                        "name": "get_weather",
                        "description": "Get current weather for a location",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {"type": "string", "description": "City name"}
                            },
                            "required": ["location"]
                        }
                    }
                ],
                "expected": {
                    "name": "get_weather",
                    "arguments": {"location": "San Francisco"}
                }
            },
            # Multiple parameters
            {
                "query": "Search for 5-star hotels in New York from Dec 1 to Dec 5",
                "functions": [
                    {
                        "name": "search_hotels",
                        "description": "Search for hotels",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {"type": "string"},
                                "check_in": {"type": "string"},
                                "check_out": {"type": "string"},
                                "rating": {"type": "integer"}
                            },
                            "required": ["location", "check_in", "check_out"]
                        }
                    }
                ],
                "expected": {
                    "name": "search_hotels",
                    "arguments": {
                        "location": "New York",
                        "check_in": "2024-12-01",
                        "check_out": "2024-12-05",
                        "rating": 5
                    }
                }
            },
            # Mathematical operation
            {
                "query": "Calculate 25 * 48",
                "functions": [
                    {
                        "name": "calculate",
                        "description": "Perform mathematical calculations",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "expression": {"type": "string", "description": "Math expression"}
                            },
                            "required": ["expression"]
                        }
                    }
                ],
                "expected": {
                    "name": "calculate",
                    "arguments": {"expression": "25 * 48"}
                }
            },
            # Database query
            {
                "query": "Get all users who registered after January 1, 2024",
                "functions": [
                    {
                        "name": "query_database",
                        "description": "Query the database",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "table": {"type": "string"},
                                "conditions": {"type": "object"},
                                "fields": {"type": "array", "items": {"type": "string"}}
                            },
                            "required": ["table", "conditions"]
                        }
                    }
                ],
                "expected": {
                    "name": "query_database",
                    "arguments": {
                        "table": "users",
                        "conditions": {"registered_after": "2024-01-01"}
                    }
                }
            },
            # File operations
            {
                "query": "Read the contents of config.json file",
                "functions": [
                    {
                        "name": "read_file",
                        "description": "Read file contents",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "filename": {"type": "string"},
                                "encoding": {"type": "string", "default": "utf-8"}
                            },
                            "required": ["filename"]
                        }
                    }
                ],
                "expected": {
                    "name": "read_file",
                    "arguments": {"filename": "config.json"}
                }
            },
            # Multiple function choice
            {
                "query": "Send an email to john@example.com with subject 'Meeting Tomorrow'",
                "functions": [
                    {
                        "name": "send_email",
                        "description": "Send an email",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "to": {"type": "string"},
                                "subject": {"type": "string"},
                                "body": {"type": "string"}
                            },
                            "required": ["to", "subject"]
                        }
                    },
                    {
                        "name": "send_sms",
                        "description": "Send SMS message",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "phone": {"type": "string"},
                                "message": {"type": "string"}
                            },
                            "required": ["phone", "message"]
                        }
                    }
                ],
                "expected": {
                    "name": "send_email",
                    "arguments": {
                        "to": "john@example.com",
                        "subject": "Meeting Tomorrow"
                    }
                }
            },
            # API call with authentication
            {
                "query": "Get user profile for user ID 12345 using my auth token abc123",
                "functions": [
                    {
                        "name": "api_call",
                        "description": "Make an authenticated API call",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "endpoint": {"type": "string"},
                                "method": {"type": "string"},
                                "auth_token": {"type": "string"},
                                "params": {"type": "object"}
                            },
                            "required": ["endpoint", "method"]
                        }
                    }
                ],
                "expected": {
                    "name": "api_call",
                    "arguments": {
                        "endpoint": "/user/profile",
                        "method": "GET",
                        "auth_token": "abc123",
                        "params": {"user_id": "12345"}
                    }
                }
            },
            # No function needed
            {
                "query": "Hello, how are you?",
                "functions": [
                    {
                        "name": "get_weather",
                        "description": "Get weather information",
                        "parameters": {"type": "object", "properties": {}}
                    }
                ],
                "expected": None  # No function call needed
            }
        ]

    def call_openai_model(
        self,
        model: str,
        query: str,
        functions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Call OpenAI model with function calling."""
        try:
            start_time = time.time()

            response = openai.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": query}],
                functions=functions,
                function_call="auto",
                temperature=0.1
            )

            latency_ms = (time.time() - start_time) * 1000

            # Extract function call
            message = response.choices[0].message

            if message.function_call:
                function_call = {
                    "name": message.function_call.name,
                    "arguments": json.loads(message.function_call.arguments)
                }
            else:
                function_call = None

            return {
                "function_call": function_call,
                "latency_ms": latency_ms,
                "raw_response": message.content,
                "error": None
            }

        except Exception as e:
            return {
                "function_call": None,
                "latency_ms": 0,
                "raw_response": None,
                "error": str(e)
            }

    def evaluate_model(
        self,
        model_name: str,
        inference_fn
    ) -> Dict[str, Any]:
        """Evaluate a single model on the test suite."""
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*60}")

        metrics = FunctionCallingMetrics()
        latency_metrics = LatencyMetrics()

        results = []
        errors = 0

        for i, test_case in enumerate(tqdm(self.test_cases, desc=f"{model_name}")):
            result = inference_fn(
                test_case["query"],
                test_case["functions"]
            )

            if result["error"]:
                errors += 1
                print(f"Error on test {i+1}: {result['error']}")
                continue

            # Convert function call to string format for metrics
            if result["function_call"]:
                prediction = json.dumps(result["function_call"])
            else:
                prediction = json.dumps({"name": "none"})

            # Update metrics
            no_function_needed = test_case["expected"] is None
            metrics.update(
                prediction,
                test_case["expected"] or {"name": "none"},
                no_function_needed
            )

            latency_metrics.add(result["latency_ms"])

            results.append({
                "query": test_case["query"],
                "expected": test_case["expected"],
                "predicted": result["function_call"],
                "latency_ms": result["latency_ms"]
            })

        # Compute final metrics
        eval_metrics = metrics.compute()
        latency_stats = latency_metrics.compute()

        # Print summary
        metrics.print_summary()
        latency_metrics.print_summary()

        return {
            "model": model_name,
            "metrics": eval_metrics,
            "latency": latency_stats,
            "total_tests": len(self.test_cases),
            "errors": errors,
            "results": results
        }

    def calculate_cost_comparison(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate cost comparison across models."""
        print(f"\n{'='*60}")
        print("Cost Comparison Analysis")
        print(f"{'='*60}\n")

        # Pricing (per 1K tokens, approximate)
        pricing = {
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03},
            "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
        }

        # Estimate tokens (rough average: query ~50, function schema ~100, response ~30)
        avg_tokens_per_call = 180

        cost_data = []

        for result in results:
            model = result["model"]

            # Get pricing
            if model in pricing:
                cost_per_1k_tokens = (pricing[model]["input"] + pricing[model]["output"]) / 2
                cost_per_call = (avg_tokens_per_call / 1000) * cost_per_1k_tokens
            else:
                # For custom models, estimate based on compute
                avg_latency_s = result["latency"]["mean_latency_ms"] / 1000
                # Assume $1/hr for GPU
                cost_per_call = (avg_latency_s / 3600) * 1.0

            cost_data.append({
                "model": model,
                "cost_per_call": cost_per_call,
                "cost_per_1k": cost_per_call * 1000,
                "accuracy": result["metrics"]["exact_match_accuracy"],
                "latency_p50": result["latency"]["p50_latency_ms"]
            })

        # Print table
        print(f"{'Model':<20} {'$/call':<12} {'$/1K calls':<12} {'Accuracy':<12} {'P50 Latency':<12}")
        print("-" * 68)

        for data in cost_data:
            print(f"{data['model']:<20} "
                  f"${data['cost_per_call']:<11.6f} "
                  f"${data['cost_per_1k']:<11.4f} "
                  f"{data['accuracy']:<11.1%} "
                  f"{data['latency_p50']:<11.0f}ms")

        # Calculate savings
        if len(cost_data) > 1:
            baseline = cost_data[0]
            print(f"\n{'='*60}")
            print("Cost Savings vs Baseline (GPT-4)")
            print(f"{'='*60}")

            for data in cost_data[1:]:
                savings = ((baseline['cost_per_call'] - data['cost_per_call']) /
                          baseline['cost_per_call'] * 100)
                print(f"{data['model']}: {savings:.1f}% cost reduction")

        print(f"{'='*60}\n")

        return cost_data

    def run_benchmark(
        self,
        models: List[str] = None,
        output_file: str = None
    ) -> Dict[str, Any]:
        """Run full benchmark on specified models."""
        if models is None:
            models = ["gpt-3.5-turbo", "gpt-4-turbo"]

        all_results = []

        # Evaluate each model
        for model in models:
            if model.startswith("gpt-"):
                # OpenAI models
                inference_fn = lambda q, f: self.call_openai_model(model, q, f)
                result = self.evaluate_model(model, inference_fn)
                all_results.append(result)
            else:
                print(f"Skipping unsupported model: {model}")

        # Cost comparison
        cost_comparison = self.calculate_cost_comparison(all_results)

        # Save results
        if output_file:
            output_data = {
                "timestamp": datetime.now().isoformat(),
                "models_evaluated": models,
                "results": all_results,
                "cost_comparison": cost_comparison
            }

            with open(output_file, 'w') as f:
                json.dump(output_data, f, indent=2)

            print(f"✓ Results saved to {output_file}")

        return {
            "results": all_results,
            "cost_comparison": cost_comparison
        }


def main():
    parser = argparse.ArgumentParser(description="Benchmark LLMs on function calling")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gpt-3.5-turbo", "gpt-4-turbo"],
        help="Models to benchmark"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="benchmark_results.json",
        help="Output file for results"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        help="OpenAI API key (or set OPENAI_API_KEY env var)"
    )

    args = parser.parse_args()

    # Check for API key
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OpenAI API key required. Set OPENAI_API_KEY or use --api-key")
        return

    # Run benchmark
    benchmark = FunctionCallingBenchmark(api_key=api_key)
    benchmark.run_benchmark(
        models=args.models,
        output_file=args.output
    )


if __name__ == "__main__":
    main()
