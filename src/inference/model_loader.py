"""
Model loading utilities for inference.
"""

import torch
from pathlib import Path
from typing import Tuple, Optional
from unsloth import FastLanguageModel


class ModelLoader:
    """Load and manage model for inference."""

    def __init__(
        self,
        model_path: str,
        max_seq_length: int = 2048,
        load_in_4bit: bool = True,
        device: Optional[str] = None
    ):
        """
        Initialize model loader.

        Args:
            model_path: Path to model directory
            max_seq_length: Maximum sequence length
            load_in_4bit: Whether to load in 4-bit quantization
            device: Device to load model on (None for auto)
        """
        self.model_path = Path(model_path)
        self.max_seq_length = max_seq_length
        self.load_in_4bit = load_in_4bit
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = None
        self.tokenizer = None

    def load(self) -> Tuple:
        """
        Load model and tokenizer.

        Returns:
            tuple: (model, tokenizer)
        """
        if not self.model_path.exists():
            raise ValueError(f"Model path does not exist: {self.model_path}")

        print(f"Loading model from {self.model_path}...")
        print(f"Device: {self.device}")
        print(f"4-bit quantization: {self.load_in_4bit}")

        # Load with Unsloth for optimized inference
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(self.model_path),
            max_seq_length=self.max_seq_length,
            dtype=None,  # Auto-detect
            load_in_4bit=self.load_in_4bit,
        )

        # Set to inference mode
        FastLanguageModel.for_inference(self.model)

        print("✓ Model loaded successfully")

        return self.model, self.tokenizer

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.1,
        top_p: float = 0.9,
        do_sample: bool = True,
    ) -> str:
        """
        Generate text from prompt.

        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            do_sample: Whether to use sampling

        Returns:
            Generated text
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        # Tokenize input
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_seq_length
        ).to(self.model.device)

        # Generate
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only the new tokens
        generated_text = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )

        return generated_text.strip()

    def unload(self):
        """Unload model to free memory."""
        if self.model is not None:
            del self.model
            self.model = None

        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None

        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("✓ Model unloaded")


class ModelCache:
    """Cache for managing multiple loaded models."""

    def __init__(self, max_models: int = 1):
        """
        Initialize model cache.

        Args:
            max_models: Maximum number of models to keep in cache
        """
        self.max_models = max_models
        self.cache = {}
        self.access_order = []

    def get(self, model_path: str, **kwargs) -> ModelLoader:
        """
        Get model from cache or load if not cached.

        Args:
            model_path: Path to model
            **kwargs: Arguments for ModelLoader

        Returns:
            ModelLoader instance
        """
        if model_path in self.cache:
            # Move to end (most recently used)
            self.access_order.remove(model_path)
            self.access_order.append(model_path)
            return self.cache[model_path]

        # Evict least recently used if cache is full
        if len(self.cache) >= self.max_models:
            lru_path = self.access_order.pop(0)
            self.cache[lru_path].unload()
            del self.cache[lru_path]

        # Load new model
        loader = ModelLoader(model_path, **kwargs)
        loader.load()

        self.cache[model_path] = loader
        self.access_order.append(model_path)

        return loader

    def clear(self):
        """Clear all cached models."""
        for loader in self.cache.values():
            loader.unload()

        self.cache.clear()
        self.access_order.clear()
