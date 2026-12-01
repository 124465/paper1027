import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.rugd_dataset import read_split_file
from navigation.cost_map import build_navigation_targets, load_mask, save_png
from navigation.label_mapping import (
    build_navigation_lookups,
    load_navigation_config,
    save_json,
    summarize_label_coverage,
)
from utils.segmentation import collect_label_values


def parse_args():
    parser = argparse.ArgumentParser(description="Build navigation supervision maps from RUGD masks")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "RUGD")
    parser.add_argument("--split", type=Path, default=None)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "navigation_label_map.json",
    )
    parser.add_argument("--output-root", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    split_path = args.split or (args.data_root / "train.txt")
    sample_ids = read_split_file(split_path)
    mask_root = args.data_root / "masks"
    output_root = args.output_root or (args.data_root / "navigation")

    config = load_navigation_config(args.config)
    label_values = collect_label_values(mask_root, sample_ids, ignore_index=config.get("ignore_index", 255))
    lookups = build_navigation_lookups(config, label_values=label_values)
    coverage = summarize_label_coverage(label_values, config)

    for sample_id in sample_ids:
        mask = load_mask(mask_root / sample_id)
        targets = build_navigation_targets(mask, lookups, config)

        save_png(output_root / "nav_class" / sample_id, targets["nav_class"])
        save_png(output_root / "risk_level" / sample_id, targets["risk_level"])
        save_png(output_root / "cost" / sample_id, targets["cost"])
        save_png(output_root / "traversable" / sample_id, targets["traversable"])

    save_json(
        output_root / "navigation_build_summary.json",
        {
            "split": str(split_path),
            "num_samples": len(sample_ids),
            "config": str(args.config),
            "coverage": coverage,
        },
    )

    print(
        f"Built navigation labels for {len(sample_ids)} samples. "
        f"Missing config labels: {coverage['missing_label_values']}"
    )


if __name__ == "__main__":
    main()
