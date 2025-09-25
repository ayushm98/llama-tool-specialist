#!/usr/bin/env python3
"""
Main training script for Llama-Tool-Specialist using Unsloth and QLoRA.
"""

import argparse
import os
import sys
from pathlib import Path
import yaml
import torch
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported
import wandb


def load_config(config_path: str) -> dict:
    """Load training configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def setup_model_and_tokenizer(config: dict):
    """
    Load and configure model with Unsloth and QLoRA.

    Returns:
        tuple: (model, tokenizer)
    """
    print("=" * 60)
    print("Loading model with Unsloth and QLoRA...")
    print("=" * 60)

    model_config = config['model']
    lora_config = config['lora']
    quant_config = config['quantization']

    # Load model with Unsloth
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_config['name'],
        max_seq_length=model_config['max_seq_length'],
        dtype=None,  # Auto-detect
        load_in_4bit=quant_config['load_in_4bit'],
    )

    print(f"✓ Loaded base model: {model_config['name']}")
    print(f"✓ Max sequence length: {model_config['max_seq_length']}")
    print(f"✓ 4-bit quantization: {quant_config['load_in_4bit']}")

    # Add LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_config['r'],
        target_modules=lora_config['target_modules'],
        lora_alpha=lora_config['lora_alpha'],
        lora_dropout=lora_config['lora_dropout'],
        bias=lora_config['bias'],
        use_gradient_checkpointing="unsloth",  # Unsloth's optimized checkpointing
        random_state=config['training']['seed'],
    )

    print(f"✓ LoRA configuration:")
    print(f"  - Rank (r): {lora_config['r']}")
    print(f"  - Alpha: {lora_config['lora_alpha']}")
    print(f"  - Target modules: {len(lora_config['target_modules'])}")
    print(f"  - Dropout: {lora_config['lora_dropout']}")

    return model, tokenizer


def load_training_data(config: dict):
    """Load training and validation datasets."""
    print("\n" + "=" * 60)
    print("Loading datasets...")
    print("=" * 60)

    data_config = config['data']

    # Load datasets from JSONL files
    train_dataset = load_dataset(
        'json',
        data_files=data_config['train_file'],
        split='train'
    )

    val_dataset = load_dataset(
        'json',
        data_files=data_config['validation_file'],
        split='train'
    )

    print(f"✓ Training examples: {len(train_dataset)}")
    print(f"✓ Validation examples: {len(val_dataset)}")

    return train_dataset, val_dataset


def create_training_arguments(config: dict) -> TrainingArguments:
    """Create training arguments from config."""
    train_config = config['training']

    # Determine compute dtype
    if train_config['bf16'] and is_bfloat16_supported():
        compute_dtype = torch.bfloat16
        bf16 = True
        fp16 = False
    else:
        compute_dtype = torch.float16
        bf16 = False
        fp16 = True

    args = TrainingArguments(
        output_dir=train_config['output_dir'],
        num_train_epochs=train_config['num_train_epochs'],
        per_device_train_batch_size=train_config['per_device_train_batch_size'],
        per_device_eval_batch_size=train_config['per_device_eval_batch_size'],
        gradient_accumulation_steps=train_config['gradient_accumulation_steps'],

        # Optimizer
        optim=train_config['optim'],
        learning_rate=train_config['learning_rate'],
        weight_decay=train_config['weight_decay'],
        max_grad_norm=train_config['max_grad_norm'],

        # Scheduler
        lr_scheduler_type=train_config['lr_scheduler_type'],
        warmup_ratio=train_config['warmup_ratio'],

        # Precision
        fp16=fp16,
        bf16=bf16,

        # Logging
        logging_steps=train_config['logging_steps'],
        logging_first_step=train_config['logging_first_step'],

        # Evaluation
        eval_strategy=train_config['eval_strategy'],
        eval_steps=train_config['eval_steps'],
        save_strategy=train_config['save_strategy'],
        save_steps=train_config['save_steps'],
        save_total_limit=train_config['save_total_limit'],

        # Other
        seed=train_config['seed'],
        dataloader_num_workers=train_config['dataloader_num_workers'],
        remove_unused_columns=train_config['remove_unused_columns'],
        report_to=train_config.get('report_to', ['tensorboard']),
        dataloader_pin_memory=train_config.get('dataloader_pin_memory', True),
        group_by_length=train_config.get('group_by_length', False),
    )

    return args


def setup_wandb(config: dict):
    """Setup Weights & Biases logging if configured."""
    wandb_config = config.get('wandb')

    if wandb_config and wandb_config.get('project'):
        wandb.init(
            project=wandb_config['project'],
            name=wandb_config.get('run_name'),
            tags=wandb_config.get('tags', []),
            config=config
        )
        print("✓ Weights & Biases logging enabled")
    else:
        print("ℹ Weights & Biases logging disabled")


def main():
    parser = argparse.ArgumentParser(description="Train Llama-Tool-Specialist model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to training configuration file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override output directory from config"
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Override output dir if provided
    if args.output_dir:
        config['training']['output_dir'] = args.output_dir

    # Create output directory
    output_dir = Path(config['training']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config to output directory
    with open(output_dir / 'training_config.yaml', 'w') as f:
        yaml.dump(config, f)

    print("\n" + "=" * 60)
    print("Llama-Tool-Specialist Training")
    print("=" * 60)
    print(f"Output directory: {output_dir}")

    # Setup wandb
    setup_wandb(config)

    # Load model and tokenizer
    model, tokenizer = setup_model_and_tokenizer(config)

    # Load datasets
    train_dataset, val_dataset = load_training_data(config)

    # Create training arguments
    training_args = create_training_arguments(config)

    # Create SFT Trainer
    print("\n" + "=" * 60)
    print("Initializing SFT Trainer...")
    print("=" * 60)

    sft_config = config['sft']

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=training_args,
        max_seq_length=sft_config['max_seq_length'],
        packing=sft_config['packing'],
        dataset_text_field=sft_config['dataset_text_field'],
        dataset_num_proc=sft_config.get('dataset_num_proc', 4),
    )

    print("✓ Trainer initialized")

    # Print training info
    print("\n" + "=" * 60)
    print("Training Configuration:")
    print("=" * 60)
    print(f"Epochs: {config['training']['num_train_epochs']}")
    print(f"Batch size (per device): {config['training']['per_device_train_batch_size']}")
    print(f"Gradient accumulation steps: {config['training']['gradient_accumulation_steps']}")
    print(f"Effective batch size: {config['training']['per_device_train_batch_size'] * config['training']['gradient_accumulation_steps']}")
    print(f"Learning rate: {config['training']['learning_rate']}")
    print(f"Total training examples: {len(train_dataset)}")
    print(f"Total validation examples: {len(val_dataset)}")

    # Calculate steps
    steps_per_epoch = len(train_dataset) // (
        config['training']['per_device_train_batch_size'] *
        config['training']['gradient_accumulation_steps']
    )
    total_steps = steps_per_epoch * config['training']['num_train_epochs']
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Total training steps: {total_steps}")

    # Start training
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    # Save final model
    print("\n" + "=" * 60)
    print("Saving final model...")
    print("=" * 60)

    final_model_path = output_dir / "final_model"
    model.save_pretrained(str(final_model_path))
    tokenizer.save_pretrained(str(final_model_path))

    print(f"✓ Model saved to {final_model_path}")

    # Save merged model (LoRA + base)
    print("\nMerging LoRA adapters with base model...")
    merged_model_path = output_dir / "merged_model"

    model.save_pretrained_merged(
        str(merged_model_path),
        tokenizer,
        save_method="merged_16bit"  # or "merged_4bit" for smaller size
    )

    print(f"✓ Merged model saved to {merged_model_path}")

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)

    if wandb.run:
        wandb.finish()


if __name__ == "__main__":
    main()
