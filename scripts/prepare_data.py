#!/usr/bin/env python3
"""
Prepare and format function calling datasets for training.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_builder import DatasetBuilder


def main():
    parser = argparse.ArgumentParser(
        description="Prepare function calling datasets for training"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data_config.yaml",
        help="Path to data configuration file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override output directory from config"
    )
    parser.add_argument(
        "--synthetic_count",
        type=int,
        default=None,
        help="Override synthetic data count from config"
    )

    args = parser.parse_args()

    # Create dataset builder
    builder = DatasetBuilder(args.config)

    # Override config if arguments provided
    if args.output_dir:
        builder.config['output']['processed_dir'] = args.output_dir

    if args.synthetic_count:
        builder.config['synthetic']['target_count'] = args.synthetic_count

    # Build datasets
    try:
        splits = builder.build()

        print("\n" + "=" * 60)
        print("Dataset preparation successful!")
        print("=" * 60)
        print(f"Train examples: {len(splits['train'])}")
        print(f"Validation examples: {len(splits['validation'])}")
        print(f"Test examples: {len(splits['test'])}")
        print("\nDatasets saved to:", builder.config['output']['processed_dir'])
        print("=" * 60)

    except Exception as e:
        print(f"\n✗ Error during dataset preparation: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
