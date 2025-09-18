"""
Evaluation metrics for function calling models.
"""

import json
from typing import Dict, List, Any, Optional
from collections import defaultdict
import numpy as np


class FunctionCallingMetrics:
    """Calculate metrics for function calling evaluation."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all metrics."""
        self.total_examples = 0
        self.exact_matches = 0
        self.function_name_matches = 0
        self.json_valid = 0
        self.no_function_correct = 0
        self.parameter_scores = []

    def is_valid_json(self, text: str) -> bool:
        """Check if text is valid JSON."""
        try:
            json.loads(text)
            return True
        except (json.JSONDecodeError, TypeError):
            return False

    def extract_function_call(self, text: str) -> Optional[Dict[str, Any]]:
        """
        Extract function call from model output.

        Args:
            text: Model output text

        Returns:
            Dictionary with 'name' and 'arguments' or None
        """
        try:
            # Try to parse as JSON
            data = json.loads(text.strip())

            # Handle different formats
            if isinstance(data, dict):
                if 'name' in data and 'arguments' in data:
                    return data
                elif 'function' in data:
                    return data['function']

            return None
        except:
            return None

    def calculate_parameter_accuracy(
        self,
        predicted: Dict[str, Any],
        ground_truth: Dict[str, Any]
    ) -> float:
        """
        Calculate parameter-level accuracy.

        Args:
            predicted: Predicted function arguments
            ground_truth: Ground truth function arguments

        Returns:
            Accuracy score (0.0 to 1.0)
        """
        if not predicted or not ground_truth:
            return 0.0

        # Convert to dict if string
        if isinstance(predicted, str):
            try:
                predicted = json.loads(predicted)
            except:
                return 0.0

        if isinstance(ground_truth, str):
            try:
                ground_truth = json.loads(ground_truth)
            except:
                return 0.0

        # Calculate overlap
        all_keys = set(predicted.keys()) | set(ground_truth.keys())
        if not all_keys:
            return 1.0  # Both empty

        correct = 0
        for key in all_keys:
            if key in predicted and key in ground_truth:
                if predicted[key] == ground_truth[key]:
                    correct += 1

        return correct / len(all_keys)

    def update(
        self,
        prediction: str,
        ground_truth: Dict[str, Any],
        no_function_needed: bool = False
    ):
        """
        Update metrics with a single prediction.

        Args:
            prediction: Model's predicted output
            ground_truth: Ground truth function call
            no_function_needed: Whether no function call is expected
        """
        self.total_examples += 1

        # Check JSON validity
        if self.is_valid_json(prediction):
            self.json_valid += 1

        # Extract predicted function call
        pred_call = self.extract_function_call(prediction)

        # Handle no function call cases
        if no_function_needed:
            if pred_call is None or pred_call.get('name') == 'none':
                self.no_function_correct += 1
                self.exact_matches += 1
            return

        # If no prediction but function was needed
        if pred_call is None:
            return

        # Check function name match
        pred_name = pred_call.get('name', '')
        gt_name = ground_truth.get('name', '')

        if pred_name == gt_name:
            self.function_name_matches += 1

            # Check parameters
            pred_args = pred_call.get('arguments', {})
            gt_args = ground_truth.get('arguments', {})

            param_acc = self.calculate_parameter_accuracy(pred_args, gt_args)
            self.parameter_scores.append(param_acc)

            # Exact match if all parameters correct
            if param_acc == 1.0:
                self.exact_matches += 1

    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics.

        Returns:
            Dictionary of metric names and values
        """
        if self.total_examples == 0:
            return {
                'exact_match_accuracy': 0.0,
                'function_name_accuracy': 0.0,
                'parameter_accuracy': 0.0,
                'json_validity_rate': 0.0,
                'no_function_f1': 0.0,
            }

        metrics = {
            'exact_match_accuracy': self.exact_matches / self.total_examples,
            'function_name_accuracy': self.function_name_matches / self.total_examples,
            'parameter_accuracy': np.mean(self.parameter_scores) if self.parameter_scores else 0.0,
            'json_validity_rate': self.json_valid / self.total_examples,
        }

        return metrics

    def print_summary(self):
        """Print a summary of metrics."""
        metrics = self.compute()

        print("\n" + "=" * 60)
        print("Evaluation Metrics")
        print("=" * 60)
        print(f"Total examples: {self.total_examples}")
        print(f"Exact match accuracy: {metrics['exact_match_accuracy']:.2%}")
        print(f"Function name accuracy: {metrics['function_name_accuracy']:.2%}")
        print(f"Parameter accuracy: {metrics['parameter_accuracy']:.2%}")
        print(f"JSON validity rate: {metrics['json_validity_rate']:.2%}")
        print("=" * 60)


class LatencyMetrics:
    """Track inference latency metrics."""

    def __init__(self):
        self.latencies = []

    def add(self, latency_ms: float):
        """Add a latency measurement."""
        self.latencies.append(latency_ms)

    def compute(self) -> Dict[str, float]:
        """Compute latency statistics."""
        if not self.latencies:
            return {
                'mean_latency_ms': 0.0,
                'p50_latency_ms': 0.0,
                'p95_latency_ms': 0.0,
                'p99_latency_ms': 0.0,
            }

        return {
            'mean_latency_ms': np.mean(self.latencies),
            'p50_latency_ms': np.percentile(self.latencies, 50),
            'p95_latency_ms': np.percentile(self.latencies, 95),
            'p99_latency_ms': np.percentile(self.latencies, 99),
        }

    def print_summary(self):
        """Print latency summary."""
        metrics = self.compute()

        print("\n" + "=" * 60)
        print("Latency Metrics")
        print("=" * 60)
        print(f"Mean: {metrics['mean_latency_ms']:.2f} ms")
        print(f"P50: {metrics['p50_latency_ms']:.2f} ms")
        print(f"P95: {metrics['p95_latency_ms']:.2f} ms")
        print(f"P99: {metrics['p99_latency_ms']:.2f} ms")
        print("=" * 60)
