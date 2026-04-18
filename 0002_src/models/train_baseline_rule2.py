from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
from sklearn.model_selection import train_test_split


# =========================
# Paths
# =========================
PROJECT_ROOT = Path(".")
INPUT_CSV = PROJECT_ROOT / "0004_results_mid" / "training_dataset_rule_II.csv"

OUTPUT_DIR = PROJECT_ROOT / "0004_results_mid" / "model_results_rule_II"
RESULTS_CSV = OUTPUT_DIR / "baseline_comparison_rule_II.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.3


# =========================
# Data loading
# =========================
def load_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required_cols = [
        "bs_raw_300kHz",
        "depth",
        "label_rule_II",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # corrected 컬럼이 없으면 raw와 동일하게 생성
    if "bs_corrected_300kHz" not in df.columns:
        df["bs_corrected_300kHz"] = df["bs_raw_300kHz"]

    return df


# =========================
# Shared split
# =========================
def make_shared_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    split_df = df.copy()

    split_df = split_df.dropna(
        subset=["bs_raw_300kHz", "bs_corrected_300kHz", "depth", "label_rule_II"]
    ).reset_index(drop=True)

    train_df, test_df = train_test_split(
        split_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=split_df["label_rule_II"],
    )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# =========================
# Train / Evaluate
# =========================
def train_and_evaluate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    bs_column: str,
    run_name: str,
) -> Dict:
    feature_cols = [bs_column, "depth"]
    label_col = "label_rule_II"

    X_train = train_df[feature_cols]
    y_train = train_df[label_col]

    X_test = test_df[feature_cols]
    y_test = test_df[label_col]

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

    save_confusion_matrix(cm, model.classes_, run_name)
    save_classification_report(report, run_name)

    result = {
        "run_name": run_name,
        "bs_column": bs_column,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
    }

    print("=" * 72)
    print(f"Run: {run_name}")
    print("=" * 72)
    print(f"Features : {feature_cols}")
    print(f"Train/Test: {len(train_df)} / {len(test_df)}")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print()
    print("Classification report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return result


def save_confusion_matrix(cm, class_labels, run_name: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
    disp.plot(ax=ax, xticks_rotation=30)
    ax.set_title(f"Confusion Matrix - {run_name}")
    fig.tight_layout()

    out_path = OUTPUT_DIR / f"confusion_matrix_{run_name}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved confusion matrix: {out_path}")


def save_classification_report(report_dict: Dict, run_name: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_df = pd.DataFrame(report_dict).transpose()
    out_path = OUTPUT_DIR / f"classification_report_{run_name}.csv"
    report_df.to_csv(out_path, index=True)

    print(f"Saved classification report: {out_path}")


# =========================
# Main
# =========================
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(INPUT_CSV)

    print("=" * 72)
    print("Rule II baseline model comparison")
    print("=" * 72)
    print(f"Input dataset: {INPUT_CSV}")
    print(f"Total rows   : {len(df)}")
    print()

    print("[Class distribution]")
    print(df["label_rule_II"].value_counts().to_string())
    print()

    train_df, test_df = make_shared_split(df)

    results: List[Dict] = []

    results.append(
        train_and_evaluate(
            train_df=train_df,
            test_df=test_df,
            bs_column="bs_raw_300kHz",
            run_name="ruleII_raw",
        )
    )

    results.append(
        train_and_evaluate(
            train_df=train_df,
            test_df=test_df,
            bs_column="bs_corrected_300kHz",
            run_name="ruleII_corrected",
        )
    )

    results_df = pd.DataFrame(results)
    results_df.to_csv(RESULTS_CSV, index=False)

    print("=" * 72)
    print("Summary")
    print("=" * 72)
    print(results_df.to_string(index=False))
    print()
    print(f"Saved summary: {RESULTS_CSV}")


if __name__ == "__main__":
    main()