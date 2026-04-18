from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "0004_results_mid" / "model_results_tabular"

EXPERIMENT_DIRS = [
    RESULT_ROOT / "rule_I" / "enhanced_raw",
    RESULT_ROOT / "rule_I" / "enhanced_corrected",
    RESULT_ROOT / "rule_II" / "enhanced_raw",
    RESULT_ROOT / "rule_II" / "enhanced_corrected",
]

OUTPUT_CSV = RESULT_ROOT / "enhanced_results_comparison.csv"

REQUIRED_COLUMNS = [
    "rule_name",
    "bs_mode",
    "model_name",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
]


def load_summary_metrics(experiment_dir: Path) -> pd.DataFrame:
    summary_path = experiment_dir / "summary_metrics.csv"
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing summary metrics file: {summary_path}. "
            "Run the training pipeline first for this experiment."
        )

    df = pd.read_csv(summary_path)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Invalid summary_metrics.csv at {summary_path}. "
            f"Missing required columns: {missing_cols}"
        )

    selected = df[REQUIRED_COLUMNS].copy()
    selected["experiment_path"] = str(experiment_dir)
    return selected


def aggregate_results() -> pd.DataFrame:
    frames = [load_summary_metrics(exp_dir) for exp_dir in EXPERIMENT_DIRS]
    merged = pd.concat(frames, axis=0, ignore_index=True)

    merged = merged.sort_values(
        by=["macro_f1", "balanced_accuracy", "accuracy"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    final_columns = REQUIRED_COLUMNS + ["experiment_path"]
    return merged[final_columns]


def main() -> None:
    if not RESULT_ROOT.exists():
        raise FileNotFoundError(
            f"Result root not found: {RESULT_ROOT}. "
            "Expected training outputs under 0004_results_mid/model_results_tabular."
        )

    result_df = aggregate_results()
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print(f"[OK] Saved aggregated comparison: {OUTPUT_CSV}")
    print(result_df.to_string(index=False))


if __name__ == "__main__":
    main()
