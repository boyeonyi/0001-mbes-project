from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol


# =========================
# Paths
# =========================
PROJECT_ROOT = Path(".")
DATA_DIR = PROJECT_ROOT / "0001_data"
MID_DIR = PROJECT_ROOT / "0004_results_mid"

EM304_BATHY_PATH = DATA_DIR / "R-Rnd2024_Kigam_EM304_Bathy_2m.tif"
EM2040_BS_PATH = DATA_DIR / "R-Rnd2024_Kigam_EM2040_BS_2m.tif"
R2_BATHY_PATH = DATA_DIR / "R-Rnd2024_Marine_Bathy_1m.tif"
R2_BS_PATH = DATA_DIR / "R-Rnd2024_Marine_BS_1m.tif"

RULE1_INPUT = MID_DIR / "training_dataset_rule_I.csv"
RULE2_INPUT = MID_DIR / "training_dataset_rule_II.csv"

RULE1_OUTPUT = MID_DIR / "training_dataset_rule_I_enhanced.csv"
RULE2_OUTPUT = MID_DIR / "training_dataset_rule_II_enhanced.csv"


# =========================
# Parameters
# =========================
WINDOW_SIZE = 5
HALF_WIN = WINDOW_SIZE // 2

BS_VALID_MIN = -80.0
BS_VALID_MAX = 0.0


# =========================
# Basic utilities
# =========================
def get_pixel_indices(transform, x: float, y: float) -> Optional[Tuple[int, int]]:
    try:
        row, col = rowcol(transform, x, y)
        return int(row), int(col)
    except Exception:
        return None


def extract_window(
    array: np.ndarray,
    row: int,
    col: int,
    half_win: int,
) -> Optional[np.ndarray]:
    r0 = row - half_win
    r1 = row + half_win + 1
    c0 = col - half_win
    c1 = col + half_win + 1

    if r0 < 0 or c0 < 0 or r1 > array.shape[0] or c1 > array.shape[1]:
        return None

    return array[r0:r1, c0:c1]


def get_point_value(array: np.ndarray, row: int, col: int) -> float:
    if row < 0 or col < 0 or row >= array.shape[0] or col >= array.shape[1]:
        return np.nan
    val = array[row, col]
    if not np.isfinite(val):
        return np.nan
    return float(val)


def mask_valid(
    window: np.ndarray,
    nodata: Optional[float],
    valid_min: Optional[float] = None,
    valid_max: Optional[float] = None,
) -> np.ndarray:
    valid = np.isfinite(window)

    if nodata is not None:
        valid &= window != nodata
    if valid_min is not None:
        valid &= window >= valid_min
    if valid_max is not None:
        valid &= window <= valid_max

    return valid


# =========================
# Bathymetry features
# =========================
def compute_slope_array(
    bathy: np.ndarray,
    transform,
    nodata: Optional[float],
) -> np.ndarray:
    xres = abs(transform.a)
    yres = abs(transform.e)

    bathy_float = bathy.astype(float).copy()

    if nodata is not None:
        bathy_float[bathy_float == nodata] = np.nan
    bathy_float[~np.isfinite(bathy_float)] = np.nan

    global_median = np.nanmedian(bathy_float)
    if np.isnan(global_median):
        raise ValueError("Bathymetry array contains no valid values.")

    filled = bathy_float.copy()
    filled[np.isnan(filled)] = global_median

    dzdy, dzdx = np.gradient(filled, yres, xres)
    slope = np.degrees(np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2)))

    if nodata is not None:
        slope[bathy == nodata] = np.nan

    return slope


def compute_local_roughness(
    bathy_array: np.ndarray,
    row: int,
    col: int,
    nodata: Optional[float],
    half_win: int = 1,
) -> float:
    win = extract_window(bathy_array, row, col, half_win)
    if win is None:
        return np.nan

    valid = np.isfinite(win)
    if nodata is not None:
        valid &= win != nodata

    if valid.sum() < 3:
        return np.nan

    return float(np.std(win[valid]))


# =========================
# Backscatter features
# =========================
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


def glcm_features(window: np.ndarray) -> Tuple[float, float]:
    qwin = quantize_bs(window, levels=16)
    glcm = glcm_0deg(qwin, levels=16)

    contrast = 0.0
    homogeneity = 0.0
    levels = glcm.shape[0]

    for i in range(levels):
        for j in range(levels):
            p = glcm[i, j]
            contrast += ((i - j) ** 2) * p
            homogeneity += p / (1.0 + abs(i - j))

    return float(contrast), float(homogeneity)


def compute_bs_window_features(
    bs_array: np.ndarray,
    row: int,
    col: int,
    nodata: Optional[float],
) -> Tuple[float, float, float, float]:
    win = extract_window(bs_array, row, col, HALF_WIN)
    if win is None:
        return np.nan, np.nan, np.nan, np.nan

    valid = mask_valid(win, nodata, BS_VALID_MIN, BS_VALID_MAX)
    if valid.sum() < (WINDOW_SIZE * WINDOW_SIZE * 0.6):
        return np.nan, np.nan, np.nan, np.nan

    v = win[valid]
    local_mean = float(np.mean(v))
    local_std = float(np.std(v))

    filled = win.astype(float).copy()
    filled[~valid] = local_mean
    filled = np.clip(filled, BS_VALID_MIN, BS_VALID_MAX)

    contrast, homogeneity = glcm_features(filled)
    return local_mean, local_std, contrast, homogeneity


# =========================
# Raster bundle
# =========================
class RasterBundle:
    def __init__(
        self,
        bs_array: np.ndarray,
        bs_transform,
        bs_nodata: Optional[float],
        bathy_array: np.ndarray,
        bathy_transform,
        bathy_nodata: Optional[float],
        slope_array: np.ndarray,
    ):
        self.bs_array = bs_array
        self.bs_transform = bs_transform
        self.bs_nodata = bs_nodata
        self.bathy_array = bathy_array
        self.bathy_transform = bathy_transform
        self.bathy_nodata = bathy_nodata
        self.slope_array = slope_array


def build_raster_bundles() -> Tuple[RasterBundle, RasterBundle]:
    with rasterio.open(EM2040_BS_PATH) as em2040_bs_src, \
         rasterio.open(EM304_BATHY_PATH) as em304_bathy_src, \
         rasterio.open(R2_BS_PATH) as r2_bs_src, \
         rasterio.open(R2_BATHY_PATH) as r2_bathy_src:

        em2040_bs = em2040_bs_src.read(1)
        em304_bathy = em304_bathy_src.read(1)
        r2_bs = r2_bs_src.read(1)
        r2_bathy = r2_bathy_src.read(1)

        print("[INFO] Computing slope array for offshore bathymetry...")
        em_slope = compute_slope_array(
            em304_bathy,
            em304_bathy_src.transform,
            em304_bathy_src.nodata,
        )

        print("[INFO] Computing slope array for coastal bathymetry...")
        r2_slope = compute_slope_array(
            r2_bathy,
            r2_bathy_src.transform,
            r2_bathy_src.nodata,
        )

        offshore = RasterBundle(
            bs_array=em2040_bs,
            bs_transform=em2040_bs_src.transform,
            bs_nodata=em2040_bs_src.nodata,
            bathy_array=em304_bathy,
            bathy_transform=em304_bathy_src.transform,
            bathy_nodata=em304_bathy_src.nodata,
            slope_array=em_slope,
        )

        coastal = RasterBundle(
            bs_array=r2_bs,
            bs_transform=r2_bs_src.transform,
            bs_nodata=r2_bs_src.nodata,
            bathy_array=r2_bathy,
            bathy_transform=r2_bathy_src.transform,
            bathy_nodata=r2_bathy_src.nodata,
            slope_array=r2_slope,
        )

    return offshore, coastal


# =========================
# Dataset enhancement
# =========================
def enhance_dataset(
    input_csv: Path,
    output_csv: Path,
    offshore: RasterBundle,
    coastal: RasterBundle,
) -> None:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_csv}")

    df = pd.read_csv(input_csv)

    required = ["X", "Y", "source_region"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {input_csv.name}: {missing}")

    bs_local_means = []
    bs_local_stds = []
    bs_glcm_contrasts = []
    bs_glcm_homogeneities = []
    slopes = []
    roughnesses = []

    total = len(df)

    for i, (_, rec) in enumerate(df.iterrows(), start=1):
        if i % 25 == 0 or i == total:
            print(f"[INFO] {input_csv.name}: processing {i}/{total}")

        x = rec["X"]
        y = rec["Y"]
        region = rec["source_region"]

        bundle = offshore if region == "offshore" else coastal

        bs_idx = get_pixel_indices(bundle.bs_transform, x, y)
        bathy_idx = get_pixel_indices(bundle.bathy_transform, x, y)

        if bs_idx is None or bathy_idx is None:
            bs_local_means.append(np.nan)
            bs_local_stds.append(np.nan)
            bs_glcm_contrasts.append(np.nan)
            bs_glcm_homogeneities.append(np.nan)
            slopes.append(np.nan)
            roughnesses.append(np.nan)
            continue

        bs_row, bs_col = bs_idx
        bt_row, bt_col = bathy_idx

        local_mean, local_std, contrast, homogeneity = compute_bs_window_features(
            bundle.bs_array,
            bs_row,
            bs_col,
            bundle.bs_nodata,
        )

        slope = get_point_value(bundle.slope_array, bt_row, bt_col)
        roughness = compute_local_roughness(
            bundle.bathy_array,
            bt_row,
            bt_col,
            bundle.bathy_nodata,
            half_win=1,
        )

        bs_local_means.append(local_mean)
        bs_local_stds.append(local_std)
        bs_glcm_contrasts.append(contrast)
        bs_glcm_homogeneities.append(homogeneity)
        slopes.append(slope)
        roughnesses.append(roughness)

    df["bs_local_mean"] = bs_local_means
    df["bs_local_std"] = bs_local_stds
    df["bs_glcm_contrast"] = bs_glcm_contrasts
    df["bs_glcm_homogeneity"] = bs_glcm_homogeneities
    df["slope"] = slopes
    df["roughness"] = roughnesses

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"[OK] Saved enhanced dataset: {output_csv}")


def main() -> None:
    print("=" * 72)
    print("Building enhanced features (optimized)")
    print("=" * 72)

    offshore, coastal = build_raster_bundles()

    enhance_dataset(RULE1_INPUT, RULE1_OUTPUT, offshore, coastal)
    enhance_dataset(RULE2_INPUT, RULE2_OUTPUT, offshore, coastal)

    print("=" * 72)
    print("Done")
    print("=" * 72)


if __name__ == "__main__":
    main()