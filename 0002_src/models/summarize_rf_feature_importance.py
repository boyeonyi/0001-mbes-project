from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "0004_results_mid"
OUTPUT_CSV = DATASET_ROOT / "model_results_tabular" / "feature_importance_summary.csv"

BASE_FEATURES = [
    "depth",
    "bs_local_mean",
    "bs_local_std",
    "bs_glcm_contrast",
    "bs_glcm_homogeneity",
    "slope",
    "roughness",
]

EXPERIMENTS = [
    {
        "rule_name": "Rule I",
        "bs_mode": "raw",
        "dataset": DATASET_ROOT / "training_dataset_rule_I_enhanced.csv",
        "label_col": "label_rule_I",
        "bs_feature": "bs_raw_300kHz",
    },
    {
        "rule_name": "Rule I",
        "bs_mode": "corrected",
        "dataset": DATASET_ROOT / "training_dataset_rule_I_enhanced.csv",
        "label_col": "label_rule_I",
        "bs_feature": "bs_corrected_300kHz",
    },
    {
        "rule_name": "Rule II",
        "bs_mode": "raw",
        "dataset": DATASET_ROOT / "training_dataset_rule_II_enhanced.csv",
        "label_col": "label_rule_II",
        "bs_feature": "bs_raw_300kHz",
    },
    {
        "rule_name": "Rule II",
        "bs_mode": "corrected",
        "dataset": DATASET_ROOT / "training_dataset_rule_II_enhanced.csv",
        "label_col": "label_rule_II",
        "bs_feature": "bs_corrected_300kHz",
    },
]


def validate_columns(df: pd.DataFrame, required: list[str], dataset_path: Path) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {dataset_path}: {missing}")


def fit_rf_and_get_importance(
    df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
) -> pd.DataFrame:
    fit_df = df.dropna(subset=[label_col]).copy()
    X = fit_df[feature_cols]
    y_raw = fit_df[label_col].astype(str)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X, y)

    importances = model.named_steps["rf"].feature_importances_
    return pd.DataFrame({"feature_name": feature_cols, "importance": importances})


def main() -> None:
    all_rows: list[dict] = []

    for exp in EXPERIMENTS:
        dataset_path = exp["dataset"]
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        df = pd.read_csv(dataset_path)
        feature_cols = [exp["bs_feature"]] + BASE_FEATURES
        validate_columns(df, feature_cols + [exp["label_col"]], dataset_path)

        imp_df = fit_rf_and_get_importance(
            df=df,
            feature_cols=feature_cols,
            label_col=exp["label_col"],
        )
        imp_df = imp_df.sort_values("importance", ascending=False).head(5).reset_index(drop=True)

        for rank, row in imp_df.iterrows():
            all_rows.append(
                {
                    "rule_name": exp["rule_name"],
                    "bs_mode": exp["bs_mode"],
                    "rank": int(rank + 1),
                    "feature_name": row["feature_name"],
                    "importance": float(row["importance"]),
                }
            )

    out_df = pd.DataFrame(all_rows).sort_values(
        by=["rule_name", "bs_mode", "rank"], ascending=[True, True, True]
    )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print(f"[OK] Saved RF feature importance summary: {OUTPUT_CSV}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
