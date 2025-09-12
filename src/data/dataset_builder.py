"""
Dataset builder for combining and processing function calling datasets.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Any, Optional
from datasets import load_dataset, Dataset, concatenate_datasets
from tqdm import tqdm
import yaml

from .formatters import Llama31ChatFormatter


class DatasetBuilder:
    """Build and process function calling datasets for training."""

    def __init__(self, config_path: str):
        """
        Initialize dataset builder.

        Args:
            config_path: Path to data configuration YAML file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.formatter = Llama31ChatFormatter(
            system_prompt=self.config['format'].get('system_prompt')
        )

        self.datasets = {}
        self.stats = {}

    def load_glaive_dataset(self) -> Dataset:
        """Load and process Glaive function calling dataset."""
        print("Loading Glaive dataset...")
        config = self.config['datasets']['glaive']

        dataset = load_dataset(
            config['name'],
            split=config['split'],
            cache_dir=self.config['cache'].get('cache_dir')
        )

        print(f"Loaded {len(dataset)} examples from Glaive")
        self.stats['glaive_original'] = len(dataset)

        return dataset

    def load_xlam_dataset(self) -> Dataset:
        """Load and process xLAM function calling dataset."""
        print("Loading xLAM dataset...")
        config = self.config['datasets']['xlam']

        dataset = load_dataset(
            config['name'],
            split=config['split'],
            cache_dir=self.config['cache'].get('cache_dir')
        )

        print(f"Loaded {len(dataset)} examples from xLAM")
        self.stats['xlam_original'] = len(dataset)

        return dataset

    def load_bfcl_dataset(self) -> Optional[Dataset]:
        """Load BFCL dataset (for evaluation only)."""
        config = self.config['datasets']['bfcl']

        if not config.get('use_for_training', False):
            print("BFCL dataset marked for evaluation only - skipping for training")
            return None

        print("Loading BFCL dataset...")

        dataset = load_dataset(
            config['name'],
            split=config['split'],
            cache_dir=self.config['cache'].get('cache_dir')
        )

        print(f"Loaded {len(dataset)} examples from BFCL")
        self.stats['bfcl_original'] = len(dataset)

        return dataset

    def filter_dataset(self, dataset: Dataset) -> Dataset:
        """
        Apply filtering criteria to dataset.

        Args:
            dataset: Input dataset

        Returns:
            Filtered dataset
        """
        filters = self.config['processing']['filters']

        original_size = len(dataset)

        # Filter by length
        if 'min_length' in filters and 'max_length' in filters:
            dataset = dataset.filter(
                lambda x: filters['min_length'] <= len(x.get('text', '').split()) <= filters['max_length']
            )

        # Remove duplicates
        if filters.get('remove_duplicates', False):
            seen = set()
            def is_unique(example):
                text = example.get('text', '')
                if text in seen:
                    return False
                seen.add(text)
                return True

            dataset = dataset.filter(is_unique)

        filtered_size = len(dataset)
        print(f"Filtered dataset: {original_size} -> {filtered_size} ({original_size - filtered_size} removed)")

        return dataset

    def format_dataset(self, dataset: Dataset, source: str) -> Dataset:
        """
        Format dataset to Llama 3.1 chat format.

        Args:
            dataset: Input dataset
            source: Dataset source name (glaive, xlam, bfcl)

        Returns:
            Formatted dataset
        """
        print(f"Formatting {source} dataset...")

        def format_example(example):
            # Convert based on source format
            if source == "glaive":
                standardized = self.formatter.convert_from_glaive(example)
            elif source == "xlam":
                standardized = self.formatter.convert_from_xlam(example)
            else:
                standardized = example

            # Format to Llama 3.1 chat template
            return self.formatter.format_example(standardized)

        formatted = dataset.map(
            format_example,
            remove_columns=dataset.column_names,
            desc=f"Formatting {source}"
        )

        return formatted

    def combine_datasets(self, datasets_list: List[Dataset]) -> Dataset:
        """
        Combine multiple datasets.

        Args:
            datasets_list: List of datasets to combine

        Returns:
            Combined dataset
        """
        print(f"Combining {len(datasets_list)} datasets...")

        combined = concatenate_datasets(datasets_list)

        print(f"Combined dataset size: {len(combined)} examples")
        self.stats['combined_size'] = len(combined)

        return combined

    def create_splits(
        self,
        dataset: Dataset,
        seed: Optional[int] = None
    ) -> Dict[str, Dataset]:
        """
        Split dataset into train/validation/test sets.

        Args:
            dataset: Input dataset
            seed: Random seed for reproducibility

        Returns:
            Dictionary with 'train', 'validation', and 'test' datasets
        """
        seed = seed or self.config['processing']['seed']

        train_ratio = self.config['processing']['train_ratio']
        val_ratio = self.config['processing']['validation_ratio']
        test_ratio = self.config['processing']['test_ratio']

        # Verify ratios sum to 1.0
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.001

        print(f"Creating splits (train: {train_ratio}, val: {val_ratio}, test: {test_ratio})...")

        # Shuffle dataset
        dataset = dataset.shuffle(seed=seed)

        total_size = len(dataset)
        train_size = int(total_size * train_ratio)
        val_size = int(total_size * val_ratio)

        splits = {
            'train': dataset.select(range(0, train_size)),
            'validation': dataset.select(range(train_size, train_size + val_size)),
            'test': dataset.select(range(train_size + val_size, total_size))
        }

        self.stats['splits'] = {
            'train': len(splits['train']),
            'validation': len(splits['validation']),
            'test': len(splits['test'])
        }

        print(f"Split sizes - Train: {len(splits['train'])}, Val: {len(splits['validation'])}, Test: {len(splits['test'])}")

        return splits

    def save_datasets(self, splits: Dict[str, Dataset]) -> None:
        """
        Save datasets to disk.

        Args:
            splits: Dictionary of datasets to save
        """
        output_dir = Path(self.config['output']['processed_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"Saving datasets to {output_dir}...")

        for split_name, dataset in splits.items():
            # Determine output path
            if split_name == 'train':
                filename = self.config['output']['train_file']
            elif split_name == 'validation':
                filename = self.config['output']['validation_file']
            else:
                filename = self.config['output']['test_file']

            output_path = output_dir / filename

            # Save as JSONL
            with open(output_path, 'w') as f:
                for example in tqdm(dataset, desc=f"Saving {split_name}"):
                    f.write(json.dumps(example) + '\n')

            print(f"Saved {split_name} to {output_path}")

        # Save statistics
        stats_path = output_dir / self.config['output']['stats_file']
        with open(stats_path, 'w') as f:
            json.dump(self.stats, f, indent=2)

        print(f"Saved statistics to {stats_path}")

    def build(self) -> Dict[str, Dataset]:
        """
        Main build pipeline.

        Returns:
            Dictionary with train/validation/test splits
        """
        print("=" * 50)
        print("Building Function Calling Dataset")
        print("=" * 50)

        datasets_to_combine = []

        # Load Glaive
        glaive_ds = self.load_glaive_dataset()
        if glaive_ds:
            glaive_formatted = self.format_dataset(glaive_ds, "glaive")
            glaive_filtered = self.filter_dataset(glaive_formatted)
            datasets_to_combine.append(glaive_filtered)

        # Load xLAM
        xlam_ds = self.load_xlam_dataset()
        if xlam_ds:
            xlam_formatted = self.format_dataset(xlam_ds, "xlam")
            xlam_filtered = self.filter_dataset(xlam_formatted)
            datasets_to_combine.append(xlam_filtered)

        # Load BFCL (if enabled for training)
        bfcl_ds = self.load_bfcl_dataset()
        if bfcl_ds:
            bfcl_formatted = self.format_dataset(bfcl_ds, "bfcl")
            bfcl_filtered = self.filter_dataset(bfcl_formatted)
            datasets_to_combine.append(bfcl_filtered)

        # Combine datasets
        combined_dataset = self.combine_datasets(datasets_to_combine)

        # Create splits
        splits = self.create_splits(combined_dataset)

        # Save datasets
        self.save_datasets(splits)

        print("=" * 50)
        print("Dataset building complete!")
        print("=" * 50)

        return splits
