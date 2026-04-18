import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "0004_results_mid" / "model_results_tabular"
OUTPUT_CSV = RESULT_ROOT / "enhanced_classwise_comparison.csv"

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
EXTRA_ROWS = {"macro avg", "weighted avg"}


def read_classification_report(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing classification report file: {path}. "
            "Run enhanced model training first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def report_to_rows(rule_name: str, bs_mode: str, model_name: str, report: dict) -> list[dict]:
    rows = []
    for class_name, metric_values in report.items():
        if class_name == "accuracy":
            continue
        if not isinstance(metric_values, dict):
            continue

        is_normal_class = class_name not in {"micro avg", "samples avg"}
        is_required_extra = class_name in EXTRA_ROWS
        if not (is_normal_class or is_required_extra):
            continue

        rows.append(
            {
                "rule_name": rule_name,
                "bs_mode": bs_mode,
                "model_name": model_name,
                "class_name": class_name,
                "precision": float(metric_values.get("precision", 0.0)),
                "recall": float(metric_values.get("recall", 0.0)),
                "f1_score": float(metric_values.get("f1-score", 0.0)),
                "support": float(metric_values.get("support", 0.0)),
            }
        )
    return rows


def aggregate() -> pd.DataFrame:
    rows = []
    for exp in EXPERIMENTS:
        exp_path = exp["path"]
        if not exp_path.exists():
            raise FileNotFoundError(
                f"Missing experiment folder: {exp_path}. "
                "Expected outputs for enhanced_raw/enhanced_corrected."
            )

        for model_name in MODELS:
            report_path = exp_path / model_name / "classification_report.json"
            report = read_classification_report(report_path)
            rows.extend(
                report_to_rows(
                    rule_name=exp["rule_name"],
                    bs_mode=exp["bs_mode"],
                    model_name=model_name,
                    report=report,
                )
            )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No class-wise rows were collected from classification_report.json files.")

    final_columns = [
        "rule_name",
        "bs_mode",
        "model_name",
        "class_name",
        "precision",
        "recall",
        "f1_score",
        "support",
    ]
    return df[final_columns]


def main() -> None:
    if not RESULT_ROOT.exists():
        raise FileNotFoundError(
            f"Result root not found: {RESULT_ROOT}. "
            "Expected training outputs under 0004_results_mid/model_results_tabular."
        )

    out_df = aggregate()
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print(f"[OK] Saved class-wise comparison: {OUTPUT_CSV}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
