from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "0004_results_mid"
PLOT_DIR = RESULT_ROOT / "feature_validation" / "plots"

RULE_DATASETS = {
    "rule_I": RESULT_ROOT / "training_dataset_rule_I_enhanced.csv",
    "rule_II": RESULT_ROOT / "training_dataset_rule_II_enhanced.csv",
}

TARGET_FEATURES = [
    "bs_local_mean",
    "bs_local_std",
    "bs_glcm_contrast",
    "bs_glcm_homogeneity",
    "slope",
    "roughness",
]


def validate_columns(df: pd.DataFrame, dataset_name: str) -> None:
    missing = [c for c in TARGET_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} missing required features: {missing}")


def save_histogram(values: pd.Series, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=40, alpha=0.8, edgecolor="black")
    ax.set_title(title)
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_boxplot(values: pd.Series, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.boxplot(values, vert=False, showfliers=True)
    ax.set_title(title)
    ax.set_xlabel("Value")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_dataset(rule_key: str, csv_path: Path) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(f"Enhanced dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    validate_columns(df, rule_key)

    for feature in TARGET_FEATURES:
        values = df[feature].dropna()
        if values.empty:
            print(f"[WARN] Skip empty feature: {rule_key}/{feature}")
            continue

        hist_path = PLOT_DIR / f"{rule_key}_{feature}_hist.png"
        box_path = PLOT_DIR / f"{rule_key}_{feature}_box.png"

        save_histogram(
            values=values,
            title=f"{rule_key} - {feature} histogram",
            output_path=hist_path,
        )
        save_boxplot(
            values=values,
            title=f"{rule_key} - {feature} boxplot",
            output_path=box_path,
        )
        print(f"[OK] Saved plots: {hist_path.name}, {box_path.name}")


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    for rule_key, csv_path in RULE_DATASETS.items():
        plot_dataset(rule_key=rule_key, csv_path=csv_path)

    print(f"[OK] Plot output directory: {PLOT_DIR}")


if __name__ == "__main__":
    main()
