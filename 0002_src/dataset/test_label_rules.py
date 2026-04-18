from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd


INPUT_CSV = Path("0001_data/2024_all_samples.csv")
OUTPUT_DIR = Path("0004_results_mid")
OUTPUT_CSV = OUTPUT_DIR / "label_distribution_comparison.csv"
OUTPUT_PNG = OUTPUT_DIR / "label_distribution_comparison.png"

REQUIRED_COLUMNS = [
    "SAMPLE",
    "GRAVEL(%)",
    "SAND(%)",
    "SILT(%)",
    "CLAY(%)",
]


def safe_ratio(numerator: float, denominator: float) -> float:
    if pd.isna(numerator) or pd.isna(denominator):
        return float("nan")
    if denominator == 0:
        return float("inf")
    return numerator / denominator


def validate_row(gravel: float, sand: float, silt: float, clay: float) -> tuple[bool, Optional[str]]:
    values = [gravel, sand, silt, clay]
    if any(pd.isna(v) for v in values):
        return False, "missing_value"

    total = gravel + sand + silt + clay
    if not (99.0 <= total <= 101.0):
        return False, f"composition_sum_not_100 ({total:.2f})"

    return True, None


def classify_rule_I(gravel: float, sand: float, silt: float, clay: float) -> str:
    mud = silt + clay
    sand_to_mud_ratio = safe_ratio(sand, mud)

    if gravel >= 80:
        return "Coarse sediment"
    if 5 <= gravel < 80 and sand_to_mud_ratio >= 9:
        return "Coarse sediment"
    if 5 <= gravel < 80 and sand_to_mud_ratio < 9:
        return "Mixed sediment"
    if gravel < 5 and sand_to_mud_ratio >= 9:
        return "Sand"
    return "Mud"


def classify_rule_II(gravel: float, sand: float, silt: float, clay: float) -> str:
    mud = silt + clay
    sand_to_mud_ratio = safe_ratio(sand, mud)

    if gravel >= 80:
        return "Coarse sediment"
    if 5 <= gravel < 80 and sand_to_mud_ratio >= 9:
        return "Coarse sediment"
    if 5 <= gravel < 80 and sand_to_mud_ratio < 9:
        return "Mixed sediment"
    if gravel < 5 and sand_to_mud_ratio >= 4:
        return "Sand"
    return "Mud"


def classify_rule_III(gravel: float, sand: float, silt: float, clay: float) -> str:
    mud = silt + clay
    sand_to_mud_ratio = safe_ratio(sand, mud)

    if gravel >= 80:
        return "Coarse sediment"
    if 30 <= gravel < 80:
        return "Mixed sediment"
    if 5 <= gravel < 30 and sand_to_mud_ratio >= 6:
        return "Mixed sediment"
    if gravel < 5 and sand_to_mud_ratio >= 6:
        return "Sand"
    return "Mud"


def load_samples(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    return df


def prepare_samples(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    warnings = []

    for _, row in df.iterrows():
        sample_id = row["SAMPLE"]
        gravel = row["GRAVEL(%)"]
        sand = row["SAND(%)"]
        silt = row["SILT(%)"]
        clay = row["CLAY(%)"]

        is_valid, reason = validate_row(gravel, sand, silt, clay)

        if not is_valid:
            warnings.append({"SAMPLE": sample_id, "warning": reason})
            continue

        mud = silt + clay
        ratio = safe_ratio(sand, mud)

        new_row = row.copy()
        new_row["MUD(%)"] = mud
        new_row["SAND_TO_MUD_RATIO"] = ratio
        records.append(new_row)

    valid_df = pd.DataFrame(records)
    warning_df = pd.DataFrame(warnings)

    return valid_df, warning_df


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["label_rule_I"] = df.apply(
        lambda r: classify_rule_I(r["GRAVEL(%)"], r["SAND(%)"], r["SILT(%)"], r["CLAY(%)"]),
        axis=1,
    )
    df["label_rule_II"] = df.apply(
        lambda r: classify_rule_II(r["GRAVEL(%)"], r["SAND(%)"], r["SILT(%)"], r["CLAY(%)"]),
        axis=1,
    )
    df["label_rule_III"] = df.apply(
        lambda r: classify_rule_III(r["GRAVEL(%)"], r["SAND(%)"], r["SILT(%)"], r["CLAY(%)"]),
        axis=1,
    )

    return df


def summarize_rule(df: pd.DataFrame, rule_col: str, rule_name: str) -> pd.DataFrame:
    counts = df[rule_col].value_counts(dropna=False)
    total = len(df)

    class_order = ["Coarse sediment", "Mixed sediment", "Sand", "Mud"]
    rows = []

    for cls in class_order:
        count = int(counts.get(cls, 0))
        pct = (count / total * 100) if total > 0 else 0.0
        rows.append(
            {
                "rule": rule_name,
                "class": cls,
                "count": count,
                "percentage": round(pct, 2),
            }
        )

    return pd.DataFrame(rows)


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    parts = [
        summarize_rule(df, "label_rule_I", "Rule I"),
        summarize_rule(df, "label_rule_II", "Rule II"),
        summarize_rule(df, "label_rule_III", "Rule III"),
    ]
    return pd.concat(parts, ignore_index=True)


def print_summary(summary_df: pd.DataFrame, total_input: int, total_valid: int, total_removed: int) -> None:
    print("=" * 72)
    print("Sediment Label Rule Comparison")
    print("=" * 72)
    print(f"Total input samples : {total_input}")
    print(f"Valid samples       : {total_valid}")
    print(f"Removed samples     : {total_removed}")
    print()

    for rule in ["Rule I", "Rule II", "Rule III"]:
        sub = summary_df[summary_df["rule"] == rule]
        print(f"[{rule}]")
        for _, row in sub.iterrows():
            print(f"  {row['class']:<16} : {int(row['count']):>3} ({row['percentage']:>5.2f}%)")
        print()


def save_warning_report(warning_df: pd.DataFrame) -> None:
    if warning_df.empty:
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    warning_path = OUTPUT_DIR / "label_rule_warnings.csv"
    warning_df.to_csv(warning_path, index=False)
    print(f"Warning report saved: {warning_path}")


def plot_summary(summary_df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rules = ["Rule I", "Rule II", "Rule III"]
    class_order = ["Coarse sediment", "Mixed sediment", "Sand", "Mud"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

    for ax, rule in zip(axes, rules):
        sub = summary_df[summary_df["rule"] == rule].copy()
        sub["class"] = pd.Categorical(sub["class"], categories=class_order, ordered=True)
        sub = sub.sort_values("class")

        ax.bar(sub["class"], sub["count"])
        ax.set_title(rule)
        ax.set_xlabel("Class")
        ax.tick_params(axis="x", rotation=25)

        for i, (_, row) in enumerate(sub.iterrows()):
            ax.text(i, row["count"] + 0.5, str(int(row["count"])), ha="center", va="bottom", fontsize=9)

    axes[0].set_ylabel("Sample count")
    fig.suptitle("Label Distribution Comparison")
    fig.tight_layout()

    plt.savefig(OUTPUT_PNG, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Bar chart saved: {OUTPUT_PNG}")


def save_outputs(summary_df: pd.DataFrame, labeled_df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Summary CSV saved: {OUTPUT_CSV}")

    labeled_path = OUTPUT_DIR / "samples_with_rule_labels.csv"
    labeled_df.to_csv(labeled_path, index=False)
    print(f"Labeled sample CSV saved: {labeled_path}")


def main() -> None:
    df = load_samples(INPUT_CSV)
    total_input = len(df)

    valid_df, warning_df = prepare_samples(df)
    total_valid = len(valid_df)
    total_removed = total_input - total_valid

    labeled_df = apply_rules(valid_df)
    summary_df = build_summary(labeled_df)

    print_summary(summary_df, total_input, total_valid, total_removed)
    save_outputs(summary_df, labeled_df)
    save_warning_report(warning_df)
    plot_summary(summary_df)


if __name__ == "__main__":
    main()