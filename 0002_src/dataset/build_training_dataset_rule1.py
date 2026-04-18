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
RESULT_DIR = PROJECT_ROOT / "0004_results_mid"

SAMPLE_CSV = DATA_DIR / "2024_all_samples.csv"

EM304_BATHY_PATH = DATA_DIR / "R-Rnd2024_Kigam_EM304_Bathy_2m.tif"
EM2040_BS_PATH = DATA_DIR / "R-Rnd2024_Kigam_EM2040_BS_2m.tif"

R2_BATHY_PATH = DATA_DIR / "R-Rnd2024_Marine_Bathy_1m.tif"
R2_BS_PATH = DATA_DIR / "R-Rnd2024_Marine_BS_1m.tif"

OUTPUT_DATASET_CSV = RESULT_DIR / "training_dataset_rule_I.csv"
OUTPUT_EXCLUDED_CSV = RESULT_DIR / "excluded_samples_rule_I.csv"


# =========================
# R2SONIC correction
# Convert R2SONIC to EM2040-equivalent BS
# Based on: R2 = 0.855 * EM2040 - 3.418
# => EM2040 ~= (R2 + 3.418) / 0.855
# =========================
R2_TO_EM_SLOPE = 0.855
R2_TO_EM_INTERCEPT = -3.418


REQUIRED_COLUMNS = [
    "SAMPLE",
    "X",
    "Y",
    "GRAVEL(%)",
    "SAND(%)",
    "SILT(%)",
    "CLAY(%)",
]


# =========================
# Rule I classification
# EMODnet Folk 5-aligned sediment scheme
# Rock excluded from supervised labels
# =========================
def safe_ratio(numerator: float, denominator: float) -> float:
    if pd.isna(numerator) or pd.isna(denominator):
        return np.nan
    if denominator == 0:
        return np.inf
    return numerator / denominator


def classify_rule_I(gravel: float, sand: float, silt: float, clay: float) -> str:
    mud = silt + clay
    sand_to_mud_ratio = safe_ratio(sand, mud)

    if gravel >= 80:
        return "Coarse sediment"
    if 5 <= gravel < 80 and sand_to_mud_ratio >= 9:
        return "Coarse sediment"
    if 5 <= gravel < 80 and sand_to_mud_ratio < 9:
        return "Mixed sediment"
    if gravel < 5 and sand_to_mud_ratio >= 9:
        return "Sand"
    return "Mud"


# =========================
# Raster helpers
# =========================
def is_valid_value(
    value: float,
    nodata: Optional[float],
    valid_min: Optional[float] = None,
    valid_max: Optional[float] = None,
) -> bool:
    if value is None:
        return False
    if np.isnan(value):
        return False
    if nodata is not None and value == nodata:
        return False
    if abs(value) > 1e20:
        return False
    if valid_min is not None and value < valid_min:
        return False
    if valid_max is not None and value > valid_max:
        return False
    return True


def sample_array_value(
    array: np.ndarray,
    transform,
    x: float,
    y: float,
    nodata: Optional[float] = None,
    valid_min: Optional[float] = None,
    valid_max: Optional[float] = None,
) -> Optional[float]:
    try:
        row, col = rowcol(transform, x, y)
    except Exception:
        return None

    if row < 0 or col < 0 or row >= array.shape[0] or col >= array.shape[1]:
        return None

    value = array[row, col]

    if not is_valid_value(float(value), nodata, valid_min, valid_max):
        return None

    return float(value)


def correct_r2_to_em_equivalent(r2_bs: float) -> float:
    return (r2_bs + 3.418) / 0.855


def sample_region_features(
    x: float,
    y: float,
    em2040_bs: np.ndarray,
    em2040_transform,
    em2040_nodata: Optional[float],
    em304_bathy: np.ndarray,
    em304_bathy_transform,
    em304_bathy_nodata: Optional[float],
    r2_bs: np.ndarray,
    r2_bs_transform,
    r2_bs_nodata: Optional[float],
    r2_bathy: np.ndarray,
    r2_bathy_transform,
    r2_bathy_nodata: Optional[float],
) -> Tuple[Optional[str], Optional[float], Optional[float], Optional[float]]:
    # Offshore: EM2040 BS + EM304 bathy
    bs_offshore = sample_array_value(
        em2040_bs,
        em2040_transform,
        x,
        y,
        nodata=em2040_nodata,
        valid_min=-80,
        valid_max=0,
    )
    depth_offshore = sample_array_value(
        em304_bathy,
        em304_bathy_transform,
        x,
        y,
        nodata=em304_bathy_nodata,
    )

    if bs_offshore is not None and depth_offshore is not None:
        return "offshore", bs_offshore, bs_offshore, depth_offshore

    # Coastal: R2SONIC BS + R2SONIC bathy
    bs_coastal = sample_array_value(
        r2_bs,
        r2_bs_transform,
        x,
        y,
        nodata=r2_bs_nodata,
        valid_min=-80,
        valid_max=0,
    )
    depth_coastal = sample_array_value(
        r2_bathy,
        r2_bathy_transform,
        x,
        y,
        nodata=r2_bathy_nodata,
    )

    if bs_coastal is not None and depth_coastal is not None:
        bs_coastal_corrected = correct_r2_to_em_equivalent(bs_coastal)
        return "coastal", bs_coastal, bs_coastal_corrected, depth_coastal

    return None, None, None, None


# =========================
# Dataset building
# =========================
def load_samples(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Sample CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    return df


def build_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    samples = load_samples(SAMPLE_CSV)

    included_rows = []
    excluded_rows = []

    with rasterio.open(EM2040_BS_PATH) as em2040_src, \
         rasterio.open(EM304_BATHY_PATH) as em304_bathy_src, \
         rasterio.open(R2_BS_PATH) as r2_bs_src, \
         rasterio.open(R2_BATHY_PATH) as r2_bathy_src:

        # Read once only
        em2040_bs = em2040_src.read(1)
        em304_bathy = em304_bathy_src.read(1)
        r2_bs = r2_bs_src.read(1)
        r2_bathy = r2_bathy_src.read(1)

        em2040_transform = em2040_src.transform
        em304_bathy_transform = em304_bathy_src.transform
        r2_bs_transform = r2_bs_src.transform
        r2_bathy_transform = r2_bathy_src.transform

        em2040_nodata = em2040_src.nodata
        em304_bathy_nodata = em304_bathy_src.nodata
        r2_bs_nodata = r2_bs_src.nodata
        r2_bathy_nodata = r2_bathy_src.nodata

        total = len(samples)

        for i, (_, row) in enumerate(samples.iterrows(), start=1):
            if i % 50 == 0 or i == total:
                print(f"[INFO] Processing sample {i}/{total}...")

            sample_id = row["SAMPLE"]
            x = row["X"]
            y = row["Y"]

            gravel = row["GRAVEL(%)"]
            sand = row["SAND(%)"]
            silt = row["SILT(%)"]
            clay = row["CLAY(%)"]

            if any(pd.isna(v) for v in [x, y, gravel, sand, silt, clay]):
                excluded_rows.append({"SAMPLE": sample_id, "reason": "missing_value"})
                continue

            total_comp = gravel + sand + silt + clay
            if not (99.0 <= total_comp <= 101.0):
                excluded_rows.append(
                    {"SAMPLE": sample_id, "reason": f"invalid_composition_sum_{total_comp:.2f}"}
                )
                continue

            label = classify_rule_I(gravel, sand, silt, clay)
            mud = silt + clay
            sand_to_mud_ratio = safe_ratio(sand, mud)

            source_region, bs_raw_300kHz, bs_corrected_300kHz, depth = sample_region_features(
                x=x,
                y=y,
                em2040_bs=em2040_bs,
                em2040_transform=em2040_transform,
                em2040_nodata=em2040_nodata,
                em304_bathy=em304_bathy,
                em304_bathy_transform=em304_bathy_transform,
                em304_bathy_nodata=em304_bathy_nodata,
                r2_bs=r2_bs,
                r2_bs_transform=r2_bs_transform,
                r2_bs_nodata=r2_bs_nodata,
                r2_bathy=r2_bathy,
                r2_bathy_transform=r2_bathy_transform,
                r2_bathy_nodata=r2_bathy_nodata,
            )

            if source_region is None:
                excluded_rows.append({"SAMPLE": sample_id, "reason": "outside_raster_or_nodata"})
                continue

            included_rows.append(
                {
                    "SAMPLE": sample_id,
                    "X": x,
                    "Y": y,
                    "LATITUDE": row.get("LATITUDE", np.nan),
                    "LONGITUDE": row.get("LONGITUDE", np.nan),
                    "MEAN": row.get("MEAN", np.nan),
                    "SORTING": row.get("SORTING", np.nan),
                    "SKEWNESS": row.get("SKEWNESS", np.nan),
                    "KURTOSIS": row.get("KURTOSIS", np.nan),
                    "GRAVEL(%)": gravel,
                    "SAND(%)": sand,
                    "SILT(%)": silt,
                    "CLAY(%)": clay,
                    "MUD(%)": mud,
                    "SAND_TO_MUD_RATIO": sand_to_mud_ratio,
                    "source_region": source_region,
                    "bs_raw_300kHz": bs_raw_300kHz,
                    "bs_corrected_300kHz": bs_corrected_300kHz,
                    "depth": depth,
                    "label_rule_I": label,
                }
            )

    return pd.DataFrame(included_rows), pd.DataFrame(excluded_rows)


def print_summary(dataset_df: pd.DataFrame, excluded_df: pd.DataFrame, total_samples: int) -> None:
    print("=" * 72)
    print("Training dataset summary (Rule I)")
    print("=" * 72)
    print(f"Total samples   : {total_samples}")
    print(f"Included samples: {len(dataset_df)}")
    print(f"Excluded samples: {len(excluded_df)}")
    print()

    if not dataset_df.empty:
        print("[Region counts]")
        print(dataset_df["source_region"].value_counts().to_string())
        print()

        print("[Class counts]")
        print(dataset_df["label_rule_I"].value_counts().to_string())
        print()

    if not excluded_df.empty:
        print("[Excluded reasons]")
        print(excluded_df["reason"].value_counts().to_string())
        print()


def save_outputs(dataset_df: pd.DataFrame, excluded_df: pd.DataFrame) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    dataset_df.to_csv(OUTPUT_DATASET_CSV, index=False)
    excluded_df.to_csv(OUTPUT_EXCLUDED_CSV, index=False)

    print(f"Saved dataset : {OUTPUT_DATASET_CSV}")
    print(f"Saved excluded: {OUTPUT_EXCLUDED_CSV}")


def main() -> None:
    total_samples = len(load_samples(SAMPLE_CSV))
    dataset_df, excluded_df = build_dataset()
    print_summary(dataset_df, excluded_df, total_samples)
    save_outputs(dataset_df, excluded_df)


if __name__ == "__main__":
    main()