from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "0001_data"
RESULT_DIR = PROJECT_ROOT / "0004_results_mid"
OUT_DIR = RESULT_DIR / "feature_validation"

RULE_I_CSV = RESULT_DIR / "training_dataset_rule_I.csv"
RULE_II_CSV = RESULT_DIR / "training_dataset_rule_II.csv"

EM2040_BS_PATH = DATA_DIR / "R-Rnd2024_Kigam_EM2040_BS_2m.tif"
R2_BS_PATH = DATA_DIR / "R-Rnd2024_Marine_BS_1m.tif"

OUT_RESULTS_CSV = OUT_DIR / "glcm_sensitivity_results.csv"
OUT_PLOT_PNG = OUT_DIR / "glcm_sensitivity_plots.png"

WINDOW_SIZES = [5, 9, 15, 21, 31]
DISTANCES = [1, 2, 4, 8]
GRAY_LEVELS = [8, 16, 32]

BS_MIN = -80.0
BS_MAX = 0.0
VALID_RATIO_THRESHOLD = 0.60


def normalize_label(label: str) -> str:
    lower = str(label).strip().lower()
    if "sand" in lower:
        return "Sand"
    if "mud" in lower:
        return "Mud"
    if "mixed" in lower:
        return "Mixed"
    if "coarse" in lower or "gravel" in lower:
        return "Coarse"
    return str(label).strip()


def load_samples() -> pd.DataFrame:
    if not RULE_I_CSV.exists():
        raise FileNotFoundError(f"Missing file: {RULE_I_CSV}")
    if not RULE_II_CSV.exists():
        raise FileNotFoundError(f"Missing file: {RULE_II_CSV}")

    r1 = pd.read_csv(RULE_I_CSV)
    r2 = pd.read_csv(RULE_II_CSV)

    need_r1 = ["SAMPLE", "X", "Y", "source_region", "label_rule_I"]
    need_r2 = ["SAMPLE", "label_rule_II"]
    miss_r1 = [c for c in need_r1 if c not in r1.columns]
    miss_r2 = [c for c in need_r2 if c not in r2.columns]
    if miss_r1:
        raise ValueError(f"Rule I CSV missing columns: {miss_r1}")
    if miss_r2:
        raise ValueError(f"Rule II CSV missing columns: {miss_r2}")

    df = r1[need_r1].merge(r2[need_r2], on="SAMPLE", how="inner", validate="one_to_one")
    df["label_rule_I_norm"] = df["label_rule_I"].map(normalize_label)
    df["label_rule_II_norm"] = df["label_rule_II"].map(normalize_label)
    return df


def load_backscatter_rasters() -> dict[str, tuple[np.ndarray, rasterio.Affine, float | None]]:
    with rasterio.open(EM2040_BS_PATH) as ds:
        em = (ds.read(1), ds.transform, ds.nodata)
    with rasterio.open(R2_BS_PATH) as ds:
        r2 = (ds.read(1), ds.transform, ds.nodata)
    return {"offshore": em, "coastal": r2}


def get_window(arr: np.ndarray, row: int, col: int, half: int) -> np.ndarray | None:
    r0, r1 = row - half, row + half + 1
    c0, c1 = col - half, col + half + 1
    if r0 < 0 or c0 < 0 or r1 > arr.shape[0] or c1 > arr.shape[1]:
        return None
    return arr[r0:r1, c0:c1]


def quantize_window(win: np.ndarray, levels: int, nodata: float | None) -> np.ndarray | None:
    valid = np.isfinite(win) & (win >= BS_MIN) & (win <= BS_MAX)
    if nodata is not None:
        valid &= win != nodata
    if valid.sum() < int(win.size * VALID_RATIO_THRESHOLD):
        return None

    fill = float(np.mean(win[valid]))
    filled = win.astype(float).copy()
    filled[~valid] = fill
    filled = np.clip(filled, BS_MIN, BS_MAX)

    scaled = (filled - BS_MIN) / (BS_MAX - BS_MIN)
    q = np.floor(scaled * (levels - 1)).astype(np.int32)
    q = np.clip(q, 0, levels - 1)
    return q


def glcm_contrast(qwin: np.ndarray, levels: int, distance: int) -> float:
    if distance <= 0 or distance >= qwin.shape[1]:
        return np.nan

    left = qwin[:, :-distance].ravel()
    right = qwin[:, distance:].ravel()
    idx = left * levels + right
    pair_counts = np.bincount(idx, minlength=levels * levels).astype(float).reshape(levels, levels)
    glcm = pair_counts + pair_counts.T
    total = glcm.sum()
    if total <= 0:
        return np.nan
    glcm /= total

    i = np.arange(levels)[:, None]
    j = np.arange(levels)[None, :]
    contrast = ((i - j) ** 2 * glcm).sum()
    return float(contrast)


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return np.nan
    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    var_a, var_b = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    pooled = ((len(a) - 1) * var_a + (len(b) - 1) * var_b) / (len(a) + len(b) - 2)
    if pooled <= 0:
        return np.nan
    return float((mean_a - mean_b) / np.sqrt(pooled))


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return np.nan
    xa = np.sort(a)
    xb = np.sort(b)
    grid = np.unique(np.concatenate([xa, xb]))
    cdf_a = np.searchsorted(xa, grid, side="right") / len(xa)
    cdf_b = np.searchsorted(xb, grid, side="right") / len(xb)
    return float(np.max(np.abs(cdf_a - cdf_b)))


def roc_auc_for_groups(pos_values: np.ndarray, neg_values: np.ndarray) -> float:
    if len(pos_values) == 0 or len(neg_values) == 0:
        return np.nan
    y_true = np.concatenate([np.ones(len(pos_values)), np.zeros(len(neg_values))])
    y_score = np.concatenate([pos_values, neg_values])
    if np.unique(y_true).size < 2:
        return np.nan
    return float(roc_auc_score(y_true, y_score))


def evaluate_setting(df_values: pd.DataFrame, value_col: str, group_name: str) -> dict:
    if group_name == "overall_sand_vs_mud":
        sand = df_values[df_values["label_rule_II_norm"] == "Sand"][value_col].dropna().to_numpy()
    else:
        switched = (
            (df_values["label_rule_II_norm"] == "Sand")
            & (df_values["label_rule_I_norm"] != "Sand")
        )
        sand = df_values[switched][value_col].dropna().to_numpy()

    mud = df_values[df_values["label_rule_II_norm"] == "Mud"][value_col].dropna().to_numpy()
    return {
        "analysis_group": group_name,
        "n_sand": int(len(sand)),
        "n_mud": int(len(mud)),
        "cohen_d": cohen_d(sand, mud),
        "ks_statistic": ks_statistic(sand, mud),
        "roc_auc": roc_auc_for_groups(sand, mud),
        "sand_mean": float(np.mean(sand)) if len(sand) > 0 else np.nan,
        "mud_mean": float(np.mean(mud)) if len(mud) > 0 else np.nan,
    }


def plot_results(results_df: pd.DataFrame, sample_values: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    overall = results_df[results_df["analysis_group"] == "overall_sand_vs_mud"].copy()
    switched = results_df[results_df["analysis_group"] == "ruleII_switched_sand_vs_mud"].copy()
    overall = overall.sort_values("roc_auc", ascending=False)
    switched = switched.sort_values("roc_auc", ascending=False)

    top_n = 12
    axes[0, 0].bar(range(min(top_n, len(overall))), overall["roc_auc"].head(top_n))
    axes[0, 0].set_title("Top ROC AUC settings (overall Sand vs Mud)")
    axes[0, 0].set_ylabel("ROC AUC")
    axes[0, 0].set_xlabel("rank")
    axes[0, 0].grid(alpha=0.3, axis="y")

    axes[0, 1].bar(range(min(top_n, len(switched))), switched["roc_auc"].head(top_n), color="darkorange")
    axes[0, 1].set_title("Top ROC AUC settings (Rule II switched Sand vs Mud)")
    axes[0, 1].set_ylabel("ROC AUC")
    axes[0, 1].set_xlabel("rank")
    axes[0, 1].grid(alpha=0.3, axis="y")

    best_overall = overall.iloc[0]
    mask_overall_sand = sample_values["label_rule_II_norm"] == "Sand"
    mask_mud = sample_values["label_rule_II_norm"] == "Mud"
    c_overall = best_overall["contrast_col"]
    box_overall = [
        sample_values.loc[mask_overall_sand, c_overall].dropna().to_numpy(),
        sample_values.loc[mask_mud, c_overall].dropna().to_numpy(),
    ]
    axes[1, 0].boxplot(box_overall, tick_labels=["Sand", "Mud"])
    axes[1, 0].set_title(
        f"Best overall boxplot\nw={int(best_overall['window_size'])}, d={int(best_overall['distance'])}, g={int(best_overall['gray_levels'])}"
    )
    axes[1, 0].grid(alpha=0.3, axis="y")

    best_switched = switched.iloc[0]
    switched_mask = (sample_values["label_rule_II_norm"] == "Sand") & (sample_values["label_rule_I_norm"] != "Sand")
    c_switched = best_switched["contrast_col"]
    box_switched = [
        sample_values.loc[switched_mask, c_switched].dropna().to_numpy(),
        sample_values.loc[mask_mud, c_switched].dropna().to_numpy(),
    ]
    axes[1, 1].boxplot(box_switched, tick_labels=["Switched Sand", "Mud"])
    axes[1, 1].set_title(
        f"Best switched boxplot\nw={int(best_switched['window_size'])}, d={int(best_switched['distance'])}, g={int(best_switched['gray_levels'])}"
    )
    axes[1, 1].grid(alpha=0.3, axis="y")

    fig.suptitle("GLCM parameter sensitivity for Sand-Mud boundary", fontsize=15)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(OUT_PLOT_PNG, dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    samples = load_samples()
    rasters = load_backscatter_rasters()
    print(f"[INFO] total samples: {len(samples)}")

    sample_values = samples.copy()
    result_rows: list[dict] = []

    for w in WINDOW_SIZES:
        half = w // 2
        for d in DISTANCES:
            for g in GRAY_LEVELS:
                col_name = f"glcm_w{w}_d{d}_g{g}"
                contrasts = []
                for rec in samples.itertuples(index=False):
                    region = str(rec.source_region)
                    if region not in rasters:
                        contrasts.append(np.nan)
                        continue

                    arr, transform, nodata = rasters[region]
                    row, col = rowcol(transform, float(rec.X), float(rec.Y))
                    win = get_window(arr, int(row), int(col), half)
                    if win is None:
                        contrasts.append(np.nan)
                        continue

                    qwin = quantize_window(win, levels=g, nodata=nodata)
                    if qwin is None:
                        contrasts.append(np.nan)
                        continue

                    contrasts.append(glcm_contrast(qwin, levels=g, distance=d))

                sample_values[col_name] = contrasts
                base = {
                    "window_size": w,
                    "distance": d,
                    "gray_levels": g,
                    "contrast_col": col_name,
                }
                for group in ["overall_sand_vs_mud", "ruleII_switched_sand_vs_mud"]:
                    metrics = evaluate_setting(sample_values, col_name, group)
                    result_rows.append({**base, **metrics})

                print(f"[INFO] done setting w={w}, d={d}, g={g}")

    results_df = pd.DataFrame(result_rows)
    results_df = results_df.sort_values(
        by=["analysis_group", "roc_auc", "ks_statistic"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    results_df.to_csv(OUT_RESULTS_CSV, index=False, encoding="utf-8-sig")

    plot_results(results_df, sample_values)

    print(f"[OK] Saved: {OUT_RESULTS_CSV}")
    print(f"[OK] Saved: {OUT_PLOT_PNG}")
    print("[INFO] Top 5 overall settings by ROC AUC:")
    print(
        results_df[results_df["analysis_group"] == "overall_sand_vs_mud"][
            ["window_size", "distance", "gray_levels", "roc_auc", "cohen_d", "ks_statistic"]
        ]
        .head(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
