from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "0004_results_mid"
VALIDATION_DIR = RESULT_ROOT / "feature_validation"

RULE_I_CSV = RESULT_ROOT / "training_dataset_rule_I_enhanced.csv"
RULE_II_CSV = RESULT_ROOT / "training_dataset_rule_II_enhanced.csv"

RULE_I_OUT = VALIDATION_DIR / "rule_I_feature_summary.csv"
RULE_II_OUT = VALIDATION_DIR / "rule_II_feature_summary.csv"
COMPARISON_OUT = VALIDATION_DIR / "rule_feature_comparison.csv"

CORE_FEATURES = [
    "bs_local_mean",
    "bs_local_std",
    "bs_glcm_contrast",
    "bs_glcm_homogeneity",
    "slope",
    "roughness",
]

REFERENCE_FEATURES = ["depth", "bs_raw_300kHz", "bs_corrected_300kHz"]
HIGH_NAN_WARNING_THRESHOLD = 0.20
NEAR_CONST_STD_THRESHOLD = 1e-6
NEAR_CONST_UNIQUE_THRESHOLD = 3


def compute_feature_summary(df: pd.DataFrame, feature_name: str) -> dict:
    s = df[feature_name]
    n_total = int(len(s))
    n_missing = int(s.isna().sum())
    missing_ratio = float(n_missing / n_total) if n_total > 0 else np.nan
    s_non_missing = s.dropna()
    n_unique = int(s_non_missing.nunique())

    if s_non_missing.empty:
        min_v = q01 = q05 = q25 = med = q75 = q95 = q99 = max_v = mean_v = std_v = np.nan
    else:
        min_v = float(s_non_missing.min())
        q01 = float(s_non_missing.quantile(0.01))
        q05 = float(s_non_missing.quantile(0.05))
        q25 = float(s_non_missing.quantile(0.25))
        med = float(s_non_missing.quantile(0.50))
        q75 = float(s_non_missing.quantile(0.75))
        q95 = float(s_non_missing.quantile(0.95))
        q99 = float(s_non_missing.quantile(0.99))
        max_v = float(s_non_missing.max())
        mean_v = float(s_non_missing.mean())
        std_v = float(s_non_missing.std(ddof=1))

    is_near_constant = bool(
        (n_unique <= NEAR_CONST_UNIQUE_THRESHOLD)
        or (np.isfinite(std_v) and std_v <= NEAR_CONST_STD_THRESHOLD)
    )

    return {
        "feature_name": feature_name,
        "n_total": n_total,
        "n_missing": n_missing,
        "missing_ratio": missing_ratio,
        "n_unique": n_unique,
        "min": min_v,
        "q01": q01,
        "q05": q05,
        "q25": q25,
        "median": med,
        "q75": q75,
        "q95": q95,
        "q99": q99,
        "max": max_v,
        "mean": mean_v,
        "std": std_v,
        "is_near_constant": is_near_constant,
    }


def summarize_dataset(csv_path: Path, rule_label: str) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Input enhanced dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing_core = [c for c in CORE_FEATURES if c not in df.columns]
    if missing_core:
        raise ValueError(f"{rule_label} dataset missing core features: {missing_core}")

    available_reference = [c for c in REFERENCE_FEATURES if c in df.columns]
    target_features = CORE_FEATURES + available_reference

    rows = [compute_feature_summary(df, feature) for feature in target_features]
    out_df = pd.DataFrame(rows)

    high_nan = out_df[out_df["missing_ratio"] >= HIGH_NAN_WARNING_THRESHOLD]
    if not high_nan.empty:
        warn_list = ", ".join(
            f"{r.feature_name}({r.missing_ratio:.2%})" for r in high_nan.itertuples(index=False)
        )
        print(f"[WARN] {rule_label} high NaN ratio features: {warn_list}")

    return out_df


def build_rule_comparison(rule_i_df: pd.DataFrame, rule_ii_df: pd.DataFrame) -> pd.DataFrame:
    merge_cols = [
        "feature_name",
        "missing_ratio",
        "n_unique",
        "mean",
        "std",
        "median",
        "q95",
    ]
    merged = rule_i_df[merge_cols].merge(
        rule_ii_df[merge_cols],
        on="feature_name",
        how="outer",
        suffixes=("_rule_I", "_rule_II"),
    )

    merged["missing_ratio_diff_abs"] = (
        merged["missing_ratio_rule_I"] - merged["missing_ratio_rule_II"]
    ).abs()
    merged["mean_diff_abs"] = (merged["mean_rule_I"] - merged["mean_rule_II"]).abs()
    merged["std_diff_abs"] = (merged["std_rule_I"] - merged["std_rule_II"]).abs()
    merged["median_diff_abs"] = (merged["median_rule_I"] - merged["median_rule_II"]).abs()
    merged["q95_diff_abs"] = (merged["q95_rule_I"] - merged["q95_rule_II"]).abs()

    return merged.sort_values("feature_name").reset_index(drop=True)


def main() -> None:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

    rule_i_summary = summarize_dataset(RULE_I_CSV, "Rule I")
    rule_ii_summary = summarize_dataset(RULE_II_CSV, "Rule II")

    rule_i_summary.to_csv(RULE_I_OUT, index=False, encoding="utf-8-sig")
    rule_ii_summary.to_csv(RULE_II_OUT, index=False, encoding="utf-8-sig")

    comparison_df = build_rule_comparison(rule_i_summary, rule_ii_summary)
    comparison_df.to_csv(COMPARISON_OUT, index=False, encoding="utf-8-sig")

    print(f"[OK] Saved: {RULE_I_OUT}")
    print(f"[OK] Saved: {RULE_II_OUT}")
    print(f"[OK] Saved: {COMPARISON_OUT}")


if __name__ == "__main__":
    main()
