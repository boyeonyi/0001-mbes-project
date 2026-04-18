from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "0004_results_mid" / "model_results_tabular"
OUTPUT_CSV = RESULT_ROOT / "sand_error_comparison.csv"

EXPERIMENTS = [
    {
        "rule_name": "Rule I",
        "bs_mode": "raw",
        "path": RESULT_ROOT / "rule_I" / "enhanced_raw",
    },
    {
        "rule_name": "Rule I",
        "bs_mode": "corrected",
        "path": RESULT_ROOT / "rule_I" / "enhanced_corrected",
    },
    {
        "rule_name": "Rule II",
        "bs_mode": "raw",
        "path": RESULT_ROOT / "rule_II" / "enhanced_raw",
    },
    {
        "rule_name": "Rule II",
        "bs_mode": "corrected",
        "path": RESULT_ROOT / "rule_II" / "enhanced_corrected",
    },
]

MODELS = ["logreg", "rf", "hgb"]
MANDATORY_TARGETS = ["Mud", "Gravel", "Mixed"]


def normalize_class_name(name: str) -> str:
    lower = name.strip().lower()
    if "sand" in lower:
        return "Sand"
    if "mud" in lower:
        return "Mud"
    if "mixed" in lower:
        return "Mixed"
    if "gravel" in lower or "coarse" in lower:
        return "Gravel"
    return name.strip()


def find_sand_label(labels: list[str]) -> str | None:
    for label in labels:
        if normalize_class_name(label) == "Sand":
            return label
    return None


def load_confusion_matrix(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing confusion matrix file: {path}. "
            "Run enhanced training first."
        )
    cm_df = pd.read_csv(path, index_col=0)
    if cm_df.empty:
        raise ValueError(f"Empty confusion matrix file: {path}")
    return cm_df


def sand_row_to_records(
    rule_name: str,
    bs_mode: str,
    model_name: str,
    cm_df: pd.DataFrame,
) -> list[dict]:
    row_labels = [str(i) for i in cm_df.index]
    col_labels = [str(c) for c in cm_df.columns]
    sand_label = find_sand_label(row_labels)
    if sand_label is None:
        raise ValueError("Sand class not found in confusion matrix index.")

    sand_counts = cm_df.loc[sand_label].to_dict()
    canonical_counts: dict[str, int] = {}
    for predicted_raw, count in sand_counts.items():
        canonical = normalize_class_name(str(predicted_raw))
        canonical_counts[canonical] = canonical_counts.get(canonical, 0) + int(count)

    for target in MANDATORY_TARGETS:
        canonical_counts.setdefault(target, 0)

    total = sum(int(v) for v in canonical_counts.values())
    if total <= 0:
        raise ValueError(
            f"Invalid Sand row total (<=0) for {rule_name}/{bs_mode}/{model_name}."
        )

    records = []
    for predicted_class, count in sorted(canonical_counts.items()):
        records.append(
            {
                "rule_name": rule_name,
                "bs_mode": bs_mode,
                "model_name": model_name,
                "predicted_class": predicted_class,
                "count": int(count),
                "proportion": float(count) / float(total),
            }
        )
    return records


def aggregate() -> pd.DataFrame:
    rows: list[dict] = []
    for exp in EXPERIMENTS:
        exp_path = exp["path"]
        if not exp_path.exists():
            raise FileNotFoundError(
                f"Missing experiment folder: {exp_path}. "
                "Expected outputs under model_results_tabular."
            )

        for model_name in MODELS:
            cm_path = exp_path / model_name / "confusion_matrix.csv"
            cm_df = load_confusion_matrix(cm_path)
            rows.extend(
                sand_row_to_records(
                    rule_name=exp["rule_name"],
                    bs_mode=exp["bs_mode"],
                    model_name=model_name,
                    cm_df=cm_df,
                )
            )

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        raise ValueError("No rows aggregated from confusion matrices.")

    out_df = out_df.sort_values(
        by=["rule_name", "bs_mode", "model_name", "predicted_class"]
    ).reset_index(drop=True)

    final_cols = [
        "rule_name",
        "bs_mode",
        "model_name",
        "predicted_class",
        "count",
        "proportion",
    ]
    return out_df[final_cols]


def main() -> None:
    if not RESULT_ROOT.exists():
        raise FileNotFoundError(
            f"Result root not found: {RESULT_ROOT}. "
            "Expected model outputs under 0004_results_mid/model_results_tabular."
        )

    out_df = aggregate()
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print(f"[OK] Saved sand error comparison: {OUTPUT_CSV}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
