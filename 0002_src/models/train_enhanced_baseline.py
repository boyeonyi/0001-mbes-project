import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "0004_results_mid"
OUTPUT_ROOT = DATASET_ROOT / "model_results_tabular"

N_SPLITS = 5
RANDOM_STATE = 42

RULE_CONFIGS = {
    "rule_I": {
        "rule_name": "Rule I",
        "dataset_filename": "training_dataset_rule_I_enhanced.csv",
        "label_col": "label_rule_I",
        "output_dirname": "rule_I",
    },
    "rule_II": {
        "rule_name": "Rule II",
        "dataset_filename": "training_dataset_rule_II_enhanced.csv",
        "label_col": "label_rule_II",
        "output_dirname": "rule_II",
    },
}

BS_MODE_CONFIGS = {
    "raw": {
        "bs_feature": "bs_raw_300kHz",
        "experiment_dirname": "enhanced_raw",
    },
    "corrected": {
        "bs_feature": "bs_corrected_300kHz",
        "experiment_dirname": "enhanced_corrected",
    },
}


def build_feature_columns(df, bs_mode="raw"):
    """
    Feature naming assumed from user description.
    Modify here if actual CSV column names are slightly different.
    """
    base_features = [
        "depth",
        "bs_local_mean",
        "bs_local_std",
        "bs_glcm_contrast",
        "bs_glcm_homogeneity",
        "slope",
        "roughness",
    ]

    if bs_mode not in BS_MODE_CONFIGS:
        raise ValueError(f"Invalid bs_mode: {bs_mode}")

    bs_feature = BS_MODE_CONFIGS[bs_mode]["bs_feature"]

    feature_cols = [bs_feature] + base_features
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    return feature_cols


def build_models(random_state=42):
    models = {}

    models["logreg"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state
        ))
    ])

    models["rf"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1
        ))
    ])

    # HistGradientBoosting에는 class_weight 직접 지원이 제한적일 수 있어
    # sample_weight를 fit 시 전달
    models["hgb"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=6,
            max_iter=300,
            random_state=random_state
        ))
    ])

    return models


def evaluate_predictions(y_true, y_pred, labels):
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }

    report = classification_report(
        y_true, y_pred,
        labels=labels,
        target_names=labels,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return metrics, report, cm


def save_outputs(output_dir, model_name, metrics, report, cm, labels, pred_df):
    model_dir = Path(output_dir) / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    with open(model_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    with open(model_dir / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(model_dir / "confusion_matrix.csv", encoding="utf-8-sig")

    pred_df.to_csv(model_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig")


def validate_rule_dataset_label_mapping(rule_key: str, dataset_path: Path, label_col: str):
    if rule_key not in RULE_CONFIGS:
        raise ValueError(f"Invalid rule key: {rule_key}")

    cfg = RULE_CONFIGS[rule_key]

    if dataset_path.parent != DATASET_ROOT:
        raise ValueError(f"Dataset must be under {DATASET_ROOT}: {dataset_path}")

    if dataset_path.name != cfg["dataset_filename"]:
        raise ValueError(
            f"Rule/dataset mismatch: {rule_key} must use {cfg['dataset_filename']}, got {dataset_path.name}"
        )

    if label_col != cfg["label_col"]:
        raise ValueError(
            f"Rule/label mismatch: {rule_key} must use {cfg['label_col']}, got {label_col}"
        )


def get_experiment_output_dir(rule_key: str, bs_mode: str) -> Path:
    if rule_key not in RULE_CONFIGS:
        raise ValueError(f"Invalid rule key: {rule_key}")
    if bs_mode not in BS_MODE_CONFIGS:
        raise ValueError(f"Invalid bs_mode: {bs_mode}")

    rule_dir = RULE_CONFIGS[rule_key]["output_dirname"]
    experiment_dir = BS_MODE_CONFIGS[bs_mode]["experiment_dirname"]
    return OUTPUT_ROOT / rule_dir / experiment_dir


def run_experiment(rule_key: str, bs_mode: str):
    rule_cfg = RULE_CONFIGS[rule_key]
    dataset_path = DATASET_ROOT / rule_cfg["dataset_filename"]
    label_col = rule_cfg["label_col"]
    output_dir = get_experiment_output_dir(rule_key, bs_mode)

    validate_rule_dataset_label_mapping(rule_key, dataset_path, label_col)

    output_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)

    if label_col not in df.columns:
        raise ValueError(f"Label column not found: {label_col} in {dataset_path}")

    feature_cols = build_feature_columns(df, bs_mode)

    df = df.copy()
    df = df.dropna(subset=[label_col])

    X = df[feature_cols]
    y_raw = df[label_col].astype(str)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = list(le.classes_)

    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    models = build_models(random_state=RANDOM_STATE)

    summary_rows = []
    combined_pred_df = pd.DataFrame({"y_true": y_raw.reset_index(drop=True)})
    if "SAMPLE" in df.columns:
        combined_pred_df.insert(0, "SAMPLE", df["SAMPLE"].reset_index(drop=True))

    for model_name, pipeline in models.items():
        print(f"\n[INFO] Running model: {model_name}")

        # out-of-fold prediction
        if model_name == "hgb":
            # sample weights for HGB
            oof_pred = np.full_like(y, fill_value=-1)

            for tr_idx, va_idx in skf.split(X, y):
                X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
                y_tr = y[tr_idx]
                w_tr = compute_sample_weight(class_weight="balanced", y=y_tr)

                pipeline.fit(X_tr, y_tr, clf__sample_weight=w_tr)
                pred = pipeline.predict(X_va)
                oof_pred[va_idx] = pred
        else:
            oof_pred = cross_val_predict(
                pipeline, X, y, cv=skf, method="predict", n_jobs=-1
            )

        y_true_names = le.inverse_transform(y)
        y_pred_names = le.inverse_transform(oof_pred)

        metrics, report, cm = evaluate_predictions(
            y_true=y_true_names,
            y_pred=y_pred_names,
            labels=class_names
        )

        pred_df = df.copy()
        pred_df["y_true"] = y_true_names
        pred_df["y_pred"] = y_pred_names

        save_outputs(
            output_dir=output_dir,
            model_name=model_name,
            metrics=metrics,
            report=report,
            cm=cm,
            labels=class_names,
            pred_df=pred_df
        )
        combined_pred_df[f"y_pred_{model_name}"] = y_pred_names

        row = {
            "rule_name": rule_cfg["rule_name"],
            "bs_mode": bs_mode,
            "model_name": model_name,
            **metrics
        }
        summary_rows.append(row)

        print(f"[RESULT] {row}")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        output_dir / "summary_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )
    combined_pred_df.to_csv(
        output_dir / "combined_oof_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    metadata = {
        "input_csv": str(dataset_path),
        "label_col": label_col,
        "rule_name": rule_cfg["rule_name"],
        "rule_key": rule_key,
        "bs_mode": bs_mode,
        "feature_cols": feature_cols,
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "n_samples": int(len(df)),
        "class_names": class_names,
    }
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n[INFO] Done: {rule_key} / {bs_mode} -> {output_dir}")


def main():
    allowed_paths = [
        OUTPUT_ROOT / "rule_I" / "enhanced_raw",
        OUTPUT_ROOT / "rule_I" / "enhanced_corrected",
        OUTPUT_ROOT / "rule_II" / "enhanced_raw",
        OUTPUT_ROOT / "rule_II" / "enhanced_corrected",
    ]
    print("[INFO] Allowed output experiment paths:")
    for p in allowed_paths:
        print(f"  - {p}")

    for rule_key in ["rule_I", "rule_II"]:
        for bs_mode in ["raw", "corrected"]:
            run_experiment(rule_key=rule_key, bs_mode=bs_mode)


if __name__ == "__main__":
    main()