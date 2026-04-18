from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "0001_data"
RESULT_DIR = PROJECT_ROOT / "0004_results_mid"
OUT_DIR = RESULT_DIR / "feature_validation" / "sample_patches"

RULE_I_ENHANCED = RESULT_DIR / "training_dataset_rule_I_enhanced.csv"
RULE_II_ENHANCED = RESULT_DIR / "training_dataset_rule_II_enhanced.csv"

EM304_BATHY_PATH = DATA_DIR / "R-Rnd2024_Kigam_EM304_Bathy_2m.tif"
EM2040_BS_PATH = DATA_DIR / "R-Rnd2024_Kigam_EM2040_BS_2m.tif"
R2_BATHY_PATH = DATA_DIR / "R-Rnd2024_Marine_Bathy_1m.tif"
R2_BS_PATH = DATA_DIR / "R-Rnd2024_Marine_BS_1m.tif"

BS_VALID_MIN = -80.0
BS_VALID_MAX = 0.0
BS_WINDOW_SIZE = 5
BS_HALF_WIN = BS_WINDOW_SIZE // 2
PATCH_SIZE = 31
PATCH_HALF = PATCH_SIZE // 2
RNG_SEED = 42

CLASS_TARGETS = {
    "Sand": 3,
    "Mud": 3,
    "Mixed": 2,
    "Coarse": 2,
}


@dataclass
class RasterBundle:
    bs_array: np.ndarray
    bs_transform: rasterio.Affine
    bs_nodata: float | None
    bathy_array: np.ndarray
    bathy_transform: rasterio.Affine
    bathy_nodata: float | None
    slope_array: np.ndarray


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


def valid_mask(window: np.ndarray, nodata: float | None, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    valid = np.isfinite(window)
    if nodata is not None:
        valid &= window != nodata
    if lo is not None:
        valid &= window >= lo
    if hi is not None:
        valid &= window <= hi
    return valid


def compute_slope_array(bathy: np.ndarray, transform: rasterio.Affine, nodata: float | None) -> np.ndarray:
    xres = abs(transform.a)
    yres = abs(transform.e)
    arr = bathy.astype(float).copy()
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan

    fill = np.nanmedian(arr)
    if np.isnan(fill):
        raise ValueError("Bathymetry has no valid values for slope computation.")
    arr[np.isnan(arr)] = fill

    dzdy, dzdx = np.gradient(arr, yres, xres)
    slope = np.degrees(np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2)))
    return slope.astype("float32")


def quantize_bs(window: np.ndarray, levels: int = 16) -> np.ndarray:
    scaled = (window - BS_VALID_MIN) / (BS_VALID_MAX - BS_VALID_MIN)
    scaled = np.clip(scaled, 0.0, 1.0)
    return np.floor(scaled * (levels - 1)).astype(np.int32)


def glcm_0deg(qwin: np.ndarray, levels: int = 16) -> np.ndarray:
    glcm = np.zeros((levels, levels), dtype=float)
    rows, cols = qwin.shape
    for r in range(rows):
        for c in range(cols - 1):
            i = qwin[r, c]
            j = qwin[r, c + 1]
            glcm[i, j] += 1.0
            glcm[j, i] += 1.0
    total = glcm.sum()
    if total > 0:
        glcm /= total
    return glcm


def glcm_contrast(window: np.ndarray) -> float:
    qwin = quantize_bs(window, levels=16)
    glcm = glcm_0deg(qwin, levels=16)
    contrast = 0.0
    levels = glcm.shape[0]
    for i in range(levels):
        for j in range(levels):
            contrast += ((i - j) ** 2) * glcm[i, j]
    return float(contrast)


def extract_patch(array: np.ndarray, center_row: int, center_col: int, half: int) -> tuple[np.ndarray, int, int]:
    r0 = max(0, center_row - half)
    r1 = min(array.shape[0], center_row + half + 1)
    c0 = max(0, center_col - half)
    c1 = min(array.shape[1], center_col + half + 1)
    patch = array[r0:r1, c0:c1]
    marker_r = center_row - r0
    marker_c = center_col - c0
    return patch, marker_r, marker_c


def local_window(array: np.ndarray, row: int, col: int, half: int) -> np.ndarray | None:
    r0 = row - half
    r1 = row + half + 1
    c0 = col - half
    c1 = col + half + 1
    if r0 < 0 or c0 < 0 or r1 > array.shape[0] or c1 > array.shape[1]:
        return None
    return array[r0:r1, c0:c1]


def compute_local_std_patch(bs_patch: np.ndarray, nodata: float | None) -> np.ndarray:
    out = np.full(bs_patch.shape, np.nan, dtype=float)
    rows, cols = bs_patch.shape
    for r in range(rows):
        for c in range(cols):
            win = local_window(bs_patch, r, c, BS_HALF_WIN)
            if win is None:
                continue
            valid = valid_mask(win, nodata, BS_VALID_MIN, BS_VALID_MAX)
            if valid.sum() < 5:
                continue
            out[r, c] = float(np.std(win[valid]))
    return out


def compute_glcm_contrast_patch(bs_patch: np.ndarray, nodata: float | None) -> np.ndarray:
    out = np.full(bs_patch.shape, np.nan, dtype=float)
    rows, cols = bs_patch.shape
    for r in range(rows):
        for c in range(cols):
            win = local_window(bs_patch, r, c, BS_HALF_WIN)
            if win is None:
                continue
            valid = valid_mask(win, nodata, BS_VALID_MIN, BS_VALID_MAX)
            if valid.sum() < 5:
                continue
            local_mean = float(np.mean(win[valid]))
            filled = win.astype(float).copy()
            filled[~valid] = local_mean
            filled = np.clip(filled, BS_VALID_MIN, BS_VALID_MAX)
            out[r, c] = glcm_contrast(filled)
    return out


def compute_roughness_patch(bathy_patch: np.ndarray, nodata: float | None) -> np.ndarray:
    out = np.full(bathy_patch.shape, np.nan, dtype=float)
    rows, cols = bathy_patch.shape
    for r in range(rows):
        for c in range(cols):
            win = local_window(bathy_patch, r, c, 1)
            if win is None:
                continue
            valid = np.isfinite(win)
            if nodata is not None:
                valid &= win != nodata
            if valid.sum() < 3:
                continue
            out[r, c] = float(np.std(win[valid]))
    return out


def read_raster_bundle() -> dict[str, RasterBundle]:
    with rasterio.open(EM2040_BS_PATH) as em_bs_src, rasterio.open(EM304_BATHY_PATH) as em_bt_src:
        em_bs = em_bs_src.read(1)
        em_bt = em_bt_src.read(1)
        em_slope = compute_slope_array(em_bt, em_bt_src.transform, em_bt_src.nodata)
        offshore = RasterBundle(
            bs_array=em_bs,
            bs_transform=em_bs_src.transform,
            bs_nodata=em_bs_src.nodata,
            bathy_array=em_bt,
            bathy_transform=em_bt_src.transform,
            bathy_nodata=em_bt_src.nodata,
            slope_array=em_slope,
        )

    with rasterio.open(R2_BS_PATH) as r2_bs_src, rasterio.open(R2_BATHY_PATH) as r2_bt_src:
        r2_bs = r2_bs_src.read(1)
        r2_bt = r2_bt_src.read(1)
        r2_slope = compute_slope_array(r2_bt, r2_bt_src.transform, r2_bt_src.nodata)
        coastal = RasterBundle(
            bs_array=r2_bs,
            bs_transform=r2_bs_src.transform,
            bs_nodata=r2_bs_src.nodata,
            bathy_array=r2_bt,
            bathy_transform=r2_bt_src.transform,
            bathy_nodata=r2_bt_src.nodata,
            slope_array=r2_slope,
        )

    return {"offshore": offshore, "coastal": coastal}


def load_merged_samples() -> pd.DataFrame:
    if not RULE_I_ENHANCED.exists():
        raise FileNotFoundError(f"Missing file: {RULE_I_ENHANCED}")
    if not RULE_II_ENHANCED.exists():
        raise FileNotFoundError(f"Missing file: {RULE_II_ENHANCED}")

    rule_i = pd.read_csv(RULE_I_ENHANCED)
    rule_ii = pd.read_csv(RULE_II_ENHANCED)

    cols_i = ["SAMPLE", "X", "Y", "source_region", "label_rule_I", "bs_local_std", "bs_glcm_contrast", "slope", "roughness"]
    cols_ii = ["SAMPLE", "label_rule_II"]
    miss_i = [c for c in cols_i if c not in rule_i.columns]
    miss_ii = [c for c in cols_ii if c not in rule_ii.columns]
    if miss_i:
        raise ValueError(f"Rule I enhanced missing columns: {miss_i}")
    if miss_ii:
        raise ValueError(f"Rule II enhanced missing columns: {miss_ii}")

    merged = rule_i[cols_i].merge(rule_ii[cols_ii], on="SAMPLE", how="inner", validate="one_to_one")
    merged["label_group"] = merged["label_rule_II"].map(normalize_label)
    return merged


def select_samples(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    selected_parts = []
    used_ids: set[str] = set()

    for cls, n_target in CLASS_TARGETS.items():
        part = df[df["label_group"] == cls].copy()
        part = part[~part["SAMPLE"].astype(str).isin(used_ids)]
        if part.empty:
            continue
        take_n = min(n_target, len(part))
        idx = rng.choice(part.index.to_numpy(), size=take_n, replace=False)
        chosen = part.loc[idx].copy()
        selected_parts.append(chosen)
        used_ids.update(chosen["SAMPLE"].astype(str).tolist())

    if not selected_parts:
        raise ValueError("No samples selected for patch inspection.")
    selected = pd.concat(selected_parts, axis=0).reset_index(drop=True)
    return selected


def get_point_value(arr: np.ndarray, row: int, col: int) -> float:
    if row < 0 or col < 0 or row >= arr.shape[0] or col >= arr.shape[1]:
        return np.nan
    v = arr[row, col]
    if not np.isfinite(v):
        return np.nan
    return float(v)


def plot_one_sample(sample: pd.Series, bundle: RasterBundle, out_path: Path) -> None:
    x = float(sample["X"])
    y = float(sample["Y"])

    bs_row, bs_col = rowcol(bundle.bs_transform, x, y)
    bt_row, bt_col = rowcol(bundle.bathy_transform, x, y)
    bs_row, bs_col = int(bs_row), int(bs_col)
    bt_row, bt_col = int(bt_row), int(bt_col)

    bs_patch, bs_mr, bs_mc = extract_patch(bundle.bs_array, bs_row, bs_col, PATCH_HALF)
    bathy_patch, bt_mr, bt_mc = extract_patch(bundle.bathy_array, bt_row, bt_col, PATCH_HALF)
    slope_patch, sl_mr, sl_mc = extract_patch(bundle.slope_array, bt_row, bt_col, PATCH_HALF)

    std_patch = compute_local_std_patch(bs_patch, bundle.bs_nodata)
    glcm_patch = compute_glcm_contrast_patch(bs_patch, bundle.bs_nodata)
    rough_patch = compute_roughness_patch(bathy_patch, bundle.bathy_nodata)

    point_vals = {
        "std": get_point_value(std_patch, bs_mr, bs_mc),
        "glcm_contrast": get_point_value(glcm_patch, bs_mr, bs_mc),
        "slope": get_point_value(slope_patch, sl_mr, sl_mc),
        "roughness": get_point_value(rough_patch, bt_mr, bt_mc),
    }

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    panels = [
        ("backscatter patch", bs_patch, (bs_mr, bs_mc), "viridis"),
        ("bathymetry patch", bathy_patch, (bt_mr, bt_mc), "terrain"),
        ("local std patch", std_patch, (bs_mr, bs_mc), "magma"),
        ("glcm contrast patch", glcm_patch, (bs_mr, bs_mc), "plasma"),
        ("slope patch", slope_patch, (sl_mr, sl_mc), "cividis"),
        ("roughness patch", rough_patch, (bt_mr, bt_mc), "inferno"),
    ]

    for ax, (title, arr, (mr, mc), cmap) in zip(axes.flatten(), panels):
        im = ax.imshow(arr, cmap=cmap)
        ax.scatter([mc], [mr], s=45, marker="x", color="red", linewidths=1.6)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    subtitle = (
        f"ID={sample['SAMPLE']} | Rule I={sample['label_rule_I']} | Rule II={sample['label_rule_II']}\n"
        f"point features: std={point_vals['std']:.4f}, glcm={point_vals['glcm_contrast']:.4f}, "
        f"slope={point_vals['slope']:.4f}, roughness={point_vals['roughness']:.4f}"
    )
    fig.suptitle(subtitle, fontsize=11)
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bundles = read_raster_bundle()
    merged = load_merged_samples()
    selected = select_samples(merged)

    print("[INFO] Selected samples by class (Rule II normalized):")
    print(selected["label_group"].value_counts().to_string())

    for row in selected.itertuples(index=False):
        sample = pd.Series(row._asdict())
        region = str(sample["source_region"])
        if region not in bundles:
            print(f"[WARN] Skip sample {sample['SAMPLE']} due to invalid region: {region}")
            continue

        out_name = f"sample_{sample['SAMPLE']}_patches.png"
        out_path = OUT_DIR / out_name
        try:
            plot_one_sample(sample, bundles[region], out_path)
            print(f"[OK] Saved: {out_path}")
        except Exception as e:
            print(f"[WARN] Failed sample {sample['SAMPLE']}: {e}")


if __name__ == "__main__":
    main()
