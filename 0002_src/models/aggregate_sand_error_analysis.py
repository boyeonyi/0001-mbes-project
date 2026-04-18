from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "0004_results_mid" / "model_results_tabular"
OUTPUT_CSV = RESULT_ROOT / "sand_error_analysis.csv"

EXPERIMENT_DIRS = [
    RESULT_ROOT / "rule_I" / "enhanced_raw",
    RESULT_ROOT / "rule_I" / "enhanced_corrected",
    RESULT_ROOT / "rule_II" / "enhanced_raw",
    RESULT_ROOT / "rule_II" / "enhanced_corrected",
]
MODEL_DIRS = ["logreg", "rf", "hgb"]


def load_confusion_matrix(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing confusion matrix file: {path}. "
            "Run training first to generate confusion_matrix.csv."
        )
    cm_df = pd.read_csv(path, index_col=0)
    if cm_df.empty:
        raise ValueError(f"Empty confusion matrix: {path}")
    return cm_df


def confusion_accuracy(cm_df: pd.DataFrame) -> float:
    cm_values = cm_df.to_numpy(dtype=float)
    total = float(cm_values.sum())
    if total <= 0:
        return -1.0
    return float(np.trace(cm_values) / total)


def pick_best_model(experiment_dir: Path) -> tuple[str, pd.DataFrame]:
    if not experiment_dir.exists():
        raise FileNotFoundError(f"Missing experiment directory: {experiment_dir}")

    best_model_name = ""
    best_cm_df = None
    best_score = -1.0

    for model_name in MODEL_DIRS:
        cm_path = experiment_dir / model_name / "confusion_matrix.csv"
        cm_df = load_confusion_matrix(cm_path)
        score = confusion_accuracy(cm_df)
        if score > best_score:
            best_score = score
            best_model_name = model_name
            best_cm_df = cm_df

    if best_cm_df is None:
        raise ValueError(f"No valid confusion matrices found in {experiment_dir}")

    print(f"[INFO] Best model for {experiment_dir}: {best_model_name} (acc={best_score:.4f})")
    return best_model_name, best_cm_df


def find_class_label(class_names: list[str], target: str) -> str | None:
    normalized = {name: name.strip().lower() for name in class_names}

    if target == "sand":
        for name, lower in normalized.items():
            if lower == "sand" or "sand" in lower:
                return name
        return None

    if target == "gravel":
        for name, lower in normalized.items():
            if "gravel" in lower or "coarse" in lower:
                return name
        return None

    if target == "mud":
        for name, lower in normalized.items():
            if "mud" in lower:
                return name
        return None

    if target == "mixed":
        for name, lower in normalized.items():
            if "mixed" in lower:
                return name
        return None

    return None


def collect_sand_errors() -> pd.DataFrame:
    totals = {"Gravel": 0, "Mud": 0, "Mixed": 0}

    for exp_dir in EXPERIMENT_DIRS:
        _, cm_df = pick_best_model(exp_dir)

        class_names = [str(c) for c in cm_df.columns]
        sand_label = find_class_label(class_names, "sand")
        if sand_label is None or sand_label not in cm_df.index:
            raise ValueError(f"Could not find Sand class in confusion matrix: {exp_dir}")

        gravel_label = find_class_label(class_names, "gravel")
        mud_label = find_class_label(class_names, "mud")
        mixed_label = find_class_label(class_names, "mixed")

        if gravel_label is not None:
            totals["Gravel"] += int(cm_df.loc[sand_label, gravel_label])
        if mud_label is not None:
            totals["Mud"] += int(cm_df.loc[sand_label, mud_label])
        if mixed_label is not None:
            totals["Mixed"] += int(cm_df.loc[sand_label, mixed_label])

    rows = [
        {"true_class": "Sand", "predicted_class": "Gravel", "count": totals["Gravel"]},
        {"true_class": "Sand", "predicted_class": "Mud", "count": totals["Mud"]},
        {"true_class": "Sand", "predicted_class": "Mixed", "count": totals["Mixed"]},
    ]
    return pd.DataFrame(rows)


def main() -> None:
    if not RESULT_ROOT.exists():
        raise FileNotFoundError(
            f"Result root not found: {RESULT_ROOT}. "
            "Expected model outputs under 0004_results_mid/model_results_tabular."
        )

    out_df = collect_sand_errors()
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print(f"[OK] Saved sand error analysis: {OUTPUT_CSV}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
