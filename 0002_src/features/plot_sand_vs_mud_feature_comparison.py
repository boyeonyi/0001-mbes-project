from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "0004_results_mid"
OUT_DIR = RESULT_ROOT / "feature_validation"
OUT_PNG = OUT_DIR / "sand_vs_mud_feature_comparison.png"

RULE_DATASETS = [
    {
        "rule_name": "Rule I",
        "csv": RESULT_ROOT / "training_dataset_rule_I_enhanced.csv",
        "label_col": "label_rule_I",
    },
    {
        "rule_name": "Rule II",
        "csv": RESULT_ROOT / "training_dataset_rule_II_enhanced.csv",
        "label_col": "label_rule_II",
    },
]

FEATURES = [
    "bs_raw_300kHz",
    "bs_corrected_300kHz",
    "bs_local_mean",
    "bs_local_std",
    "bs_glcm_contrast",
    "bs_glcm_homogeneity",
    "slope",
    "roughness",
]


def normalize_class_name(label: str) -> str:
    lower = str(label).strip().lower()
    if "sand" in lower:
        return "Sand"
    if "mud" in lower:
        return "Mud"
    return str(label).strip()


def load_filtered_df(csv_path: Path, label_col: str) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Enhanced dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required_cols = FEATURES + [label_col]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    out = df[required_cols].copy()
    out["class_name"] = out[label_col].map(normalize_class_name)
    out = out[out["class_name"].isin(["Sand", "Mud"])].copy()
    if out.empty:
        raise ValueError(f"No Sand/Mud samples found in {csv_path}")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data_by_rule: dict[str, pd.DataFrame] = {}
    for cfg in RULE_DATASETS:
        data_by_rule[cfg["rule_name"]] = load_filtered_df(cfg["csv"], cfg["label_col"])

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for i, feature in enumerate(FEATURES):
        ax = axes[i]
        ri = data_by_rule["Rule I"]
        rii = data_by_rule["Rule II"]

        ri_sand = ri.loc[ri["class_name"] == "Sand", feature].dropna().values
        ri_mud = ri.loc[ri["class_name"] == "Mud", feature].dropna().values
        rii_sand = rii.loc[rii["class_name"] == "Sand", feature].dropna().values
        rii_mud = rii.loc[rii["class_name"] == "Mud", feature].dropna().values

        box_data = [ri_sand, ri_mud, rii_sand, rii_mud]
        bp = ax.boxplot(
            box_data,
            patch_artist=True,
            showfliers=True,
            tick_labels=["R1-Sand", "R1-Mud", "R2-Sand", "R2-Mud"],
        )
        box_colors = ["#f4a261", "#457b9d", "#e76f51", "#1d3557"]
        for patch, color in zip(bp["boxes"], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(feature)
        ax.grid(alpha=0.25, axis="y")

    fig.suptitle("Sand vs Mud Feature Comparison (Rule I / Rule II)", fontsize=16)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)

    print(f"[OK] Saved plot: {OUT_PNG}")


if __name__ == "__main__":
    main()
