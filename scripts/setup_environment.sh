#!/bin/bash

set -e

echo "========================================="
echo "Llama-Tool-Specialist Environment Setup"
echo "========================================="

# Check if running on GPU instance
if ! command -v nvidia-smi &> /dev/null; then
    echo "WARNING: nvidia-smi not found. This project requires a CUDA-capable GPU."
    echo "Continuing anyway for CPU-only setup..."
else
    echo "GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $PYTHON_VERSION"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
else
    echo "Virtual environment already exists"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA support (adjust CUDA version as needed)
echo "Installing PyTorch..."
if command -v nvidia-smi &> /dev/null; then
    # Install PyTorch with CUDA 12.1 support
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
else
    # Install CPU-only PyTorch
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
fi

# Install other requirements
echo "Installing project requirements..."
pip install -r requirements.txt

# Create .gitkeep files for empty directories
touch data/raw/.gitkeep
touch data/processed/.gitkeep
touch data/test/.gitkeep
touch models/.gitkeep
touch logs/.gitkeep

# Create __init__.py files for Python packages
touch src/__init__.py
touch src/data/__init__.py
touch src/training/__init__.py
touch src/evaluation/__init__.py
touch src/inference/__init__.py

# Login to HuggingFace (required for Llama 3.1 access)
echo ""
echo "========================================="
echo "HuggingFace Authentication"
echo "========================================="
echo "You need to authenticate with HuggingFace to access Llama 3.1 models."
echo "1. Create an account at https://huggingface.co"
echo "2. Accept the Llama 3.1 license at https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct"
echo "3. Create an access token at https://huggingface.co/settings/tokens"
echo ""
read -p "Have you completed the above steps? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    huggingface-cli login
else
    echo "Please complete HuggingFace setup before training."
fi

echo ""
echo "========================================="
echo "Setup Complete!"
echo "========================================="
echo ""
echo "Next steps:"
echo "1. Activate the environment: source venv/bin/activate"
echo "2. Download datasets: python scripts/download_datasets.py --all"
echo "3. Prepare data: python scripts/prepare_data.py"
echo "4. Start training: python scripts/train_model.py --config configs/training_config.yaml"
echo ""
