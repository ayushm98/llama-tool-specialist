# Function Calling Benchmark

A comprehensive benchmarking framework for evaluating LLM function calling capabilities across multiple models.

## Features

- **Multi-Model Support**: Compare GPT-3.5, GPT-4, and custom models
- **Comprehensive Test Suite**: 8+ test cases covering various function calling scenarios
- **Detailed Metrics**: Accuracy, JSON validity, latency (P50/P95/P99), parameter precision
- **Cost Analysis**: Automatic cost-per-call calculations and savings comparison
- **Production-Ready**: JSON export for further analysis and reporting

## Quick Start

### 1. Install Dependencies

```bash
pip install openai tqdm numpy
```

### 2. Set API Key

```bash
export OPENAI_API_KEY="your-api-key-here"
```

### 3. Run Benchmark

```bash
# Compare GPT-3.5 and GPT-4 Turbo
python scripts/benchmark_models.py

# Specify custom models
python scripts/benchmark_models.py --models gpt-3.5-turbo gpt-4

# Custom output file
python scripts/benchmark_models.py --output my_results.json
```

## Test Cases

The benchmark includes 8 diverse test scenarios:

1. **Simple Function Call**: Weather query
2. **Multiple Parameters**: Hotel search with dates and ratings
3. **Mathematical Operations**: Calculator functions
4. **Database Queries**: Complex conditional queries
5. **File Operations**: Read/write file operations
6. **Function Selection**: Choosing between multiple available functions
7. **API Calls**: Authenticated API requests
8. **No Function Needed**: Handling conversational queries

## Metrics Tracked

### Accuracy Metrics
- **Exact Match Accuracy**: Percentage of perfect function calls (name + all parameters)
- **Function Name Accuracy**: Percentage of correct function selections
- **Parameter Accuracy**: Average accuracy of parameter extraction
- **JSON Validity Rate**: Percentage of valid JSON outputs

### Performance Metrics
- **Mean Latency**: Average response time
- **P50/P95/P99 Latency**: Percentile latencies for SLA planning
- **Error Rate**: Failed API calls or invalid responses

### Cost Metrics
- **Cost per Call**: Estimated cost per function call
- **Cost per 1K Calls**: Projected cost at scale
- **Cost Savings**: Percentage reduction vs baseline (GPT-4)

## Sample Output

```
==============================================================
Evaluating: gpt-3.5-turbo
==============================================================

==============================================================
Evaluation Metrics
==============================================================
Total examples: 8
Exact match accuracy: 87.50%
Function name accuracy: 100.00%
Parameter accuracy: 92.50%
JSON validity rate: 100.00%
==============================================================

==============================================================
Latency Metrics
==============================================================
Mean: 842.35 ms
P50: 789.12 ms
P95: 1205.43 ms
P99: 1305.67 ms
==============================================================

==============================================================
Cost Comparison Analysis
==============================================================

Model                $/call       $/1K calls   Accuracy     P50 Latency
--------------------------------------------------------------------
gpt-4                $0.000162    $0.1620      100.0%       856ms
gpt-3.5-turbo        $0.000018    $0.0180      87.5%        789ms

==============================================================
Cost Savings vs Baseline (GPT-4)
==============================================================
gpt-3.5-turbo: 88.9% cost reduction
==============================================================
```

## Extending the Benchmark

### Add Custom Test Cases

Edit `scripts/benchmark_models.py` and add to `_create_test_suite()`:

```python
{
    "query": "Your custom query",
    "functions": [
        {
            "name": "custom_function",
            "description": "Function description",
            "parameters": {...}
        }
    ],
    "expected": {
        "name": "custom_function",
        "arguments": {...}
    }
}
```

### Add Custom Models

Implement a custom inference function:

```python
def my_model_inference(query: str, functions: List[Dict]) -> Dict:
    # Your model logic here
    return {
        "function_call": {"name": "...", "arguments": {...}},
        "latency_ms": ...,
        "error": None
    }

# Add to benchmark
benchmark = FunctionCallingBenchmark()
result = benchmark.evaluate_model("my-model", my_model_inference)
```

## Results Format

Results are saved as JSON with the following structure:

```json
{
  "timestamp": "2025-09-25T14:30:00",
  "models_evaluated": ["gpt-3.5-turbo", "gpt-4-turbo"],
  "results": [
    {
      "model": "gpt-3.5-turbo",
      "metrics": {
        "exact_match_accuracy": 0.875,
        "function_name_accuracy": 1.0,
        "parameter_accuracy": 0.925,
        "json_validity_rate": 1.0
      },
      "latency": {
        "mean_latency_ms": 842.35,
        "p50_latency_ms": 789.12,
        "p95_latency_ms": 1205.43,
        "p99_latency_ms": 1305.67
      },
      "total_tests": 8,
      "errors": 0
    }
  ],
  "cost_comparison": [...]
}
```

## Use Cases

- **Model Selection**: Choose the best model for your use case based on cost/accuracy tradeoff
- **Performance Monitoring**: Track function calling quality over time
- **A/B Testing**: Compare different models or prompt strategies
- **Cost Optimization**: Identify opportunities for cost reduction
- **SLA Planning**: Use latency percentiles for service level agreements

## License

MIT License - see main project LICENSE file
