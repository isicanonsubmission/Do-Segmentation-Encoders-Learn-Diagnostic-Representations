from argparse import ArgumentParser
from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.isic2020_splits import create_grouped_stratified_splits

try:
    from experiments.isic2020.config import (
        DATA_ROOT,
        SEED,
        SPLIT_DIR,
        TEST_FRACTION,
        TRAIN_FRACTION,
        VAL_FRACTION,
    )
except ModuleNotFoundError:
    DATA_ROOT = Path("resources/data/isic2020")
    SPLIT_DIR = DATA_ROOT / "splits"
    SEED = 42
    TRAIN_FRACTION = 0.70
    VAL_FRACTION = 0.15
    TEST_FRACTION = 0.15


def parse_args():
    parser = ArgumentParser(description="Create deterministic ISIC 2020 train/val/test split CSVs.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT, help="ISIC 2020 data directory.")
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR, help="Output directory for split CSVs.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for grouped split assignment.")
    parser.add_argument("--train-fraction", type=float, default=TRAIN_FRACTION)
    parser.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    parser.add_argument("--test-fraction", type=float, default=TEST_FRACTION)
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing split files.")
    parser.add_argument(
        "--allow-missing-images",
        action="store_true",
        help="Keep metadata rows even when a matching JPG is missing.",
    )
    parser.add_argument(
        "--allow-duplicate-leakage",
        action="store_true",
        help="Do not force duplicate image pairs into the same split.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    summary = create_grouped_stratified_splits(
        args.data_root,
        split_dir=args.split_dir,
        ratios=(args.train_fraction, args.val_fraction, args.test_fraction),
        seed=args.seed,
        require_images=not args.allow_missing_images,
        keep_duplicates_together=not args.allow_duplicate_leakage,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
