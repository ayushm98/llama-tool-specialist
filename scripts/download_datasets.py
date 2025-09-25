#!/usr/bin/env python3
"""
Download function calling datasets from HuggingFace.
"""

import argparse
from pathlib import Path
from datasets import load_dataset
import yaml


def download_dataset(name: str, split: str, cache_dir: Path) -> None:
    """Download a single dataset."""
    print(f"\nDownloading {name}...")
    try:
        dataset = load_dataset(name, split=split, cache_dir=str(cache_dir))
        print(f"✓ Downloaded {len(dataset)} examples from {name}")
    except Exception as e:
        print(f"✗ Failed to download {name}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Download function calling datasets")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data_config.yaml",
        help="Path to data configuration file"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download all datasets"
    )
    parser.add_argument(
        "--glaive",
        action="store_true",
        help="Download Glaive dataset only"
    )
    parser.add_argument(
        "--xlam",
        action="store_true",
        help="Download xLAM dataset only"
    )
    parser.add_argument(
        "--bfcl",
        action="store_true",
        help="Download BFCL dataset only"
    )

    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Ensure cache directory exists
    cache_dir = Path(config['cache'].get('cache_dir', 'data/.cache'))
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Downloading Function Calling Datasets")
    print("=" * 60)

    # Download datasets based on flags
    if args.all or args.glaive:
        glaive_config = config['datasets']['glaive']
        download_dataset(
            glaive_config['name'],
            glaive_config['split'],
            cache_dir
        )

    if args.all or args.xlam:
        xlam_config = config['datasets']['xlam']
        download_dataset(
            xlam_config['name'],
            xlam_config['split'],
            cache_dir
        )

    if args.all or args.bfcl:
        bfcl_config = config['datasets']['bfcl']
        download_dataset(
            bfcl_config['name'],
            bfcl_config['split'],
            cache_dir
        )

    print("\n" + "=" * 60)
    print("Download complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
