# Llama-Tool-Specialist

A specialized 8B-parameter Llama model fine-tuned for efficient function calling, achieving 70-90% cost reduction compared to GPT-4.

## Overview

**Llama-Tool-Specialist** is a fine-tuned Llama 3.1 8B model optimized for function calling tasks. It replaces expensive GPT-4 API calls with a cost-efficient, locally-hostable alternative while maintaining high accuracy.

### Key Features

- **Cost Efficient**: 70-90% cost reduction vs GPT-4 (~$0.001 vs $0.011 per call)
- **High Accuracy**: Target >85% on Berkeley Function Calling Leaderboard
- **Fast Training**: 18-20 hours on A100 GPU (~$22 total cost)
- **Production Ready**: OpenAI-compatible API for drop-in replacement
- **Optimized**: QLoRA + Unsloth for efficient training and inference

### Tech Stack

- **Base Model**: Meta-Llama-3.1-8B-Instruct
- **Training**: PyTorch, Unsloth, Hugging Face TRL, QLoRA (4-bit)
- **Data**: Glaive (113K) + xLAM (60K) + Synthetic (25K) = ~175K examples
- **API**: FastAPI with OpenAI-compatible endpoints

## Quick Start

### 1. Setup Environment

```bash
# Clone the repository
cd llama-tool-specialist

# Run setup script
bash scripts/setup_environment.sh

# Activate virtual environment
source venv/bin/activate
```

### 2. Download Datasets

```bash
python scripts/download_datasets.py --all
```

### 3. Prepare Training Data

```bash
python scripts/prepare_data.py \
  --output_dir data/processed \
  --synthetic_count 25000
```

### 4. Train Model

```bash
python scripts/train_model.py \
  --config configs/training_config.yaml \
  --output_dir models/llama-tool-specialist-v1
```

Training takes 18-20 hours on an A100 GPU.

### 5. Evaluate Model

```bash
python scripts/evaluate_model.py \
  --model_path models/llama-tool-specialist-v1/merged_model \
  --benchmark bfcl \
  --output evaluation_results.json
```

### 6. Deploy API

```bash
python -m src.inference.api_server \
  --model_path models/llama-tool-specialist-v1/merged_model \
  --host 0.0.0.0 \
  --port 8000
```

## Usage

### API Example

The API is OpenAI-compatible, making it a drop-in replacement:

```python
import requests

response = requests.post(
    "http://localhost:8000/v1/chat/completions",
    json={
        "model": "llama-tool-specialist",
        "messages": [
            {"role": "user", "content": "What's the weather in San Francisco?"}
        ],
        "functions": [
            {
                "name": "get_weather",
                "description": "Get current weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"}
                    },
                    "required": ["location"]
                }
            }
        ]
    }
)

print(response.json())
```

### Python SDK Usage

```python
from src.inference.model_loader import ModelLoader
from src.data.formatters import Llama31ChatFormatter

# Load model
loader = ModelLoader("models/llama-tool-specialist-v1/merged_model")
loader.load()

# Format prompt
formatter = Llama31ChatFormatter()
prompt = formatter.create_chat_message(
    user_message="Get weather for NYC",
    functions=[...],
    assistant_response="",
    function_call=None
)

# Generate
response = loader.generate(prompt, max_new_tokens=256)
print(response)
```

## Project Structure

```
llama-tool-specialist/
├── configs/              # Configuration files
│   ├── training_config.yaml
│   └── data_config.yaml
├── data/                 # Datasets
│   ├── raw/
│   ├── processed/
│   └── test/
├── src/                  # Source code
│   ├── data/            # Data processing
│   ├── training/        # Training utilities
│   ├── evaluation/      # Evaluation metrics
│   └── inference/       # API and inference
├── scripts/             # Executable scripts
│   ├── setup_environment.sh
│   ├── download_datasets.py
│   ├── prepare_data.py
│   ├── train_model.py
│   └── evaluate_model.py
├── models/              # Saved models
├── logs/                # Training logs
└── README.md
```

## Performance Targets

### Success Criteria

| Metric | MVP | Target | Stretch |
|--------|-----|--------|---------|
| BFCL Accuracy | >80% | >85% | >88% |
| JSON Validity | >90% | >95% | >98% |
| Cost Reduction | >50% | >70% | >90% |
| Inference Latency | <1000ms | <500ms | <300ms |

### Cost Comparison

| Model | Cost per Call | Cost per 1K Calls |
|-------|---------------|-------------------|
| GPT-4 Turbo | $0.011 | $11.00 |
| Llama-Tool-Specialist (A10G) | $0.00121 | $1.21 |
| Llama-Tool-Specialist (Serverless) | $0.00014 | $0.14 |
| **Savings** | **90%** | **90%** |

## Training Details

### Dataset Composition

- **Glaive Function Calling V2**: 113K examples (high volume)
- **Salesforce xLAM-60k**: 60K examples (high quality, 88% BFCL proven)
- **Synthetic Data**: 25K examples (edge cases, domain-specific)
- **Total**: ~175K training examples

### QLoRA Configuration

```yaml
quantization: 4-bit NF4 with double quantization
lora_rank: 16
lora_alpha: 32
target_modules: All attention + FFN layers
dropout: 0.05
```

### Training Hyperparameters

```yaml
learning_rate: 2e-4
epochs: 2
batch_size: 2 (per device)
gradient_accumulation: 8 (effective batch: 16)
optimizer: adamw_8bit
scheduler: cosine with 10% warmup
max_seq_length: 2048
```

### Compute Requirements

- **Minimum**: 24GB VRAM (RTX 4090, A10)
- **Recommended**: A100 40GB
- **Training Time**: 18-20 hours
- **Training Cost**: ~$22 (Lambda Labs A100 @ $1.10/hr)

## Configuration

### Training Config (`configs/training_config.yaml`)

Edit this file to customize training hyperparameters, LoRA settings, and output directories.

### Data Config (`configs/data_config.yaml`)

Configure dataset sources, processing options, and output formats.

## Evaluation

Run comprehensive evaluation on BFCL benchmark:

```bash
python scripts/evaluate_model.py \
  --model_path models/llama-tool-specialist-v1/merged_model \
  --benchmark bfcl \
  --max_examples 1000 \
  --output results.json
```

Metrics tracked:
- Exact match accuracy
- Function name accuracy
- Parameter accuracy
- JSON validity rate
- Inference latency (p50, p95, p99)
- Cost per call

## Deployment

### Local Development

```bash
python -m src.inference.api_server \
  --model_path models/llama-tool-specialist-v1/merged_model \
  --port 8000
```

### Production Deployment

For production, consider:
- **AWQ Quantization**: 2-3x faster inference
- **vLLM**: High-throughput serving
- **Docker**: Containerized deployment
- **Monitoring**: Prometheus + Grafana

## Roadmap

### Phase 2 Enhancements

- [ ] DPO/RLHF for preference optimization (target: 90%+ BFCL)
- [ ] Multi-step function calling
- [ ] Streaming support
- [ ] Multi-language function schemas (Java, JS, SQL)
- [ ] Tool use agent with autonomous execution

## License

This project uses Llama 3.1, which is licensed under the Llama 3.1 Community License.
Training data licenses:
- Glaive: Apache 2.0
- xLAM: CC-BY-4.0
- BFCL: Apache 2.0

## Acknowledgments

- Meta AI for Llama 3.1
- Unsloth for optimized training
- Berkeley for BFCL benchmark
- Salesforce for xLAM dataset
- Glaive for function calling dataset

## Citation

If you use this project, please cite:

```bibtex
@software{llama_tool_specialist,
  title={Llama-Tool-Specialist: Fine-tuned Llama 3.1 for Function Calling},
  year={2024},
  url={https://github.com/yourusername/llama-tool-specialist}
}
```
