from pathlib import Path

import pandas as pd

import train_enhanced_baseline as base_train


def build_class_distribution(dataset_path: Path, label_col: str) -> pd.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)
    if label_col not in df.columns:
        raise ValueError(f"Label column not found: {label_col} in {dataset_path}")

    labels = df[label_col].dropna().astype(str)
    if labels.empty:
        raise ValueError(f"No valid labels found in {dataset_path} for column {label_col}")

    counts = labels.value_counts()
    total = int(counts.sum())

    class_dist_df = pd.DataFrame(
        {
            "class_name": counts.index,
            "count": counts.values,
            "proportion": counts.values / total,
        }
    )
    return class_dist_df.reset_index(drop=True)


def save_and_print_class_distribution(rule_key: str, bs_mode: str) -> None:
    rule_cfg = base_train.RULE_CONFIGS[rule_key]
    dataset_path = base_train.DATASET_ROOT / rule_cfg["dataset_filename"]
    label_col = rule_cfg["label_col"]

    base_train.validate_rule_dataset_label_mapping(rule_key, dataset_path, label_col)
    output_dir = base_train.get_experiment_output_dir(rule_key, bs_mode)
    output_dir.mkdir(parents=True, exist_ok=True)

    class_dist_df = build_class_distribution(dataset_path, label_col)
    out_path = output_dir / "class_distribution.csv"
    class_dist_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"[INFO] Class distribution saved: {out_path}")
    print(class_dist_df.to_string(index=False))


def main() -> None:
    print("[INFO] Running enhanced baseline with class distribution export")

    for rule_key in ["rule_I", "rule_II"]:
        for bs_mode in ["raw", "corrected"]:
            base_train.run_experiment(rule_key=rule_key, bs_mode=bs_mode)
            save_and_print_class_distribution(rule_key=rule_key, bs_mode=bs_mode)


if __name__ == "__main__":
    main()
