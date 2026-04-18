from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import from_bounds, transform as window_transform

SENTINEL_NODATA_ABS_THRESHOLD = 1e20
# 유효 backscatter (dB) — NoData 센티넬 및 물리 범위 밖 값 제외
BS_DB_MIN = -80.0
BS_DB_MAX = 0.0
REG_SLOPE = 0.855
REG_INTERCEPT = -3.418


def mask_invalid_backscatter(arr: np.ndarray, abs_threshold: float = SENTINEL_NODATA_ABS_THRESHOLD):
    # Keep only finite values and remove huge sentinel-like NoData values (e.g. 1e38, -3.4e38).
    valid = np.isfinite(arr) & (np.abs(arr) < abs_threshold)
    cleaned = arr.astype("float32", copy=True)
    cleaned[~valid] = np.nan
    return cleaned


def valid_bs_range_mask(arr: np.ndarray, lo: float = BS_DB_MIN, hi: float = BS_DB_MAX):
    return np.isfinite(arr) & (arr >= lo) & (arr <= hi)


def get_overlap_bounds(bounds_a, bounds_b):
    left = max(bounds_a.left, bounds_b.left)
    right = min(bounds_a.right, bounds_b.right)
    bottom = max(bounds_a.bottom, bounds_b.bottom)
    top = min(bounds_a.top, bounds_b.top)
    return left, bottom, right, top


def read_overlap_on_em_grid(em_path: Path, r2_path: Path):
    with rasterio.open(em_path) as em_ds, rasterio.open(r2_path) as r2_ds:
        overlap = get_overlap_bounds(em_ds.bounds, r2_ds.bounds)
        left, bottom, right, top = overlap

        if not (left < right and bottom < top):
            raise ValueError("두 래스터의 겹치는 영역이 없습니다.")

        em_window = from_bounds(left, bottom, right, top, em_ds.transform)
        em_window = em_window.round_offsets().round_lengths()
        em_data = em_ds.read(1, window=em_window, masked=True).astype("float32")
        em_data = em_data.filled(np.nan)
        em_data = mask_invalid_backscatter(em_data)

        em_overlap_transform = window_transform(em_window, em_ds.transform)
        r2_on_em = np.full(em_data.shape, np.nan, dtype="float32")

        reproject(
            source=rasterio.band(r2_ds, 1),
            destination=r2_on_em,
            src_transform=r2_ds.transform,
            src_crs=r2_ds.crs,
            src_nodata=np.nan,
            dst_transform=em_overlap_transform,
            dst_crs=em_ds.crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        r2_on_em = mask_invalid_backscatter(r2_on_em)

    return em_data, r2_on_em, overlap


def plot_scatter(em_values, r2_values, output_path: Path, max_points: int = 200_000):
    if em_values.size == 0:
        raise ValueError("유효한 겹침 픽셀이 없어 산점도를 만들 수 없습니다.")

    if em_values.size > max_points:
        idx = np.random.default_rng(42).choice(em_values.size, max_points, replace=False)
        x = em_values[idx]
        y = r2_values[idx]
    else:
        x = em_values
        y = r2_values

    plt.figure(figsize=(7, 7))
    plt.scatter(x, y, s=3, alpha=0.2)
    plt.plot([BS_DB_MIN, BS_DB_MAX], [BS_DB_MIN, BS_DB_MAX], "r--", linewidth=1)
    plt.xlim(BS_DB_MIN, BS_DB_MAX)
    plt.ylim(BS_DB_MIN, BS_DB_MAX)
    plt.xlabel("EM2040 Backscatter (dB)")
    plt.ylabel("R2SONIC Backscatter (dB)")
    plt.title(f"Scatter Plot (Overlap, valid BS {BS_DB_MIN:g}–{BS_DB_MAX:g} dB)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_scatter_with_regression(
    em_values, y_values, output_path: Path, title: str, y_label: str, max_points: int = 200_000
):
    if em_values.size == 0:
        raise ValueError("유효한 겹침 픽셀이 없어 산점도를 만들 수 없습니다.")

    if em_values.size > max_points:
        idx = np.random.default_rng(42).choice(em_values.size, max_points, replace=False)
        x = em_values[idx]
        y = y_values[idx]
    else:
        x = em_values
        y = y_values

    slope, intercept = np.polyfit(x, y, 1)
    fit_y = slope * np.array([BS_DB_MIN, BS_DB_MAX]) + intercept

    plt.figure(figsize=(7, 7))
    plt.scatter(x, y, s=3, alpha=0.2, label="Overlap pixels")
    plt.plot([BS_DB_MIN, BS_DB_MAX], [BS_DB_MIN, BS_DB_MAX], "r--", linewidth=1, label="1:1 line")
    plt.plot(
        [BS_DB_MIN, BS_DB_MAX],
        fit_y,
        color="black",
        linewidth=1.5,
        label=f"Regression: y={slope:.3f}x+{intercept:.3f}",
    )
    plt.xlim(BS_DB_MIN, BS_DB_MAX)
    plt.ylim(BS_DB_MIN, BS_DB_MAX)
    plt.xlabel("EM2040 Backscatter (dB)")
    plt.ylabel(y_label)
    plt.title(title)
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_difference_map(diff_map, overlap_bounds, output_path: Path, map_label: str, title: str):
    left, bottom, right, top = overlap_bounds
    extent = [left, right, bottom, top]

    vmax = np.nanpercentile(np.abs(diff_map), 98)
    vmax = max(vmax, 1e-6)

    plt.figure(figsize=(10, 7))
    img = plt.imshow(
        diff_map,
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        extent=extent,
        origin="upper",
    )
    plt.colorbar(img, label=map_label)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_histograms_before_after(
    em_values, r2_values, r2_corrected_values, output_path: Path, bins: int = 100
):
    if em_values.size == 0:
        raise ValueError("유효한 겹침 픽셀이 없어 히스토그램을 만들 수 없습니다.")

    hist_bins = np.linspace(BS_DB_MIN, BS_DB_MAX, bins + 1)

    plt.figure(figsize=(9, 6))
    plt.hist(em_values, bins=hist_bins, alpha=0.45, density=True, label="EM2040")
    plt.hist(r2_values, bins=hist_bins, alpha=0.45, density=True, label="R2SONIC (before)")
    plt.hist(
        r2_corrected_values,
        bins=hist_bins,
        alpha=0.45,
        density=True,
        label="R2SONIC (corrected)",
    )
    plt.xlabel("Backscatter (dB)")
    plt.ylabel("Density")
    plt.title(f"Histogram Comparison Before/After Offset (valid BS {BS_DB_MIN:g}–{BS_DB_MAX:g} dB)")
    plt.xlim(BS_DB_MIN, BS_DB_MAX)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def rmse(values: np.ndarray):
    return float(np.sqrt(np.mean(values**2)))


def main():
    project_root = Path(__file__).resolve().parents[1]
    em_path = project_root / "0001_data" / "R-Rnd2024_Kigam_EM2040_BS_2m.tif"
    r2_path = project_root / "0001_data" / "R-Rnd2024_Marine_BS_1m.tif"
    output_dir = project_root / "0004_results_mid"
    output_dir.mkdir(parents=True, exist_ok=True)

    em_data, r2_on_em, overlap_bounds = read_overlap_on_em_grid(em_path, r2_path)
    # 겹침 픽셀: 센티넬 NoData 제거 후, 양쪽 모두 유효 BS 범위 [-80, 0] dB
    valid = valid_bs_range_mask(em_data) & valid_bs_range_mask(r2_on_em)
    em_values = em_data[valid]
    r2_values = r2_on_em[valid]
    # 주어진 회귀식: R2 = 0.855 * EM - 3.418
    # EM 기준 보정: R2_corrected(EM-equivalent) = (R2 - b) / a
    r2_corrected_values = (r2_values - REG_INTERCEPT) / REG_SLOPE

    # 보정 후에도 물리 범위 내 값만 유지
    corrected_valid = valid_bs_range_mask(r2_corrected_values)
    em_values = em_values[corrected_valid]
    r2_values = r2_values[corrected_valid]
    r2_corrected_values = r2_corrected_values[corrected_valid]

    diff_after = r2_corrected_values - em_values
    mean_diff = float(np.mean(diff_after))
    median_diff = float(np.median(diff_after))
    rmse_after = rmse(diff_after)

    diff_map_after = np.full_like(em_data, np.nan, dtype="float32")
    corrected_map = (r2_on_em - REG_INTERCEPT) / REG_SLOPE
    corrected_map_valid = valid & valid_bs_range_mask(corrected_map)
    diff_map_after[corrected_map_valid] = corrected_map[corrected_map_valid] - em_data[corrected_map_valid]

    plot_scatter_with_regression(
        em_values,
        r2_corrected_values,
        output_dir / "scatter_em2040_vs_r2_corrected.png",
        title=(
            "Scatter (EM2040 vs R2 corrected by y=0.855x-3.418, "
            f"valid BS {BS_DB_MIN:g}–{BS_DB_MAX:g} dB)"
        ),
        y_label="R2SONIC Corrected (EM-equivalent, dB)",
    )
    plot_difference_map(
        diff_map_after,
        overlap_bounds,
        output_dir / "difference_map_after_r2corr_minus_em.png",
        map_label="R2SONIC corrected - EM2040 (dB)",
        title=(
            "Difference Map (R2 corrected - EM2040, "
            f"valid BS {BS_DB_MIN:g}–{BS_DB_MAX:g} dB)"
        ),
    )
    plot_histograms_before_after(
        em_values,
        r2_values,
        r2_corrected_values,
        output_dir / "hist_compare_before_after_regression_correction.png",
    )

    print(f"완료: 유효 픽셀 수 (BS {BS_DB_MIN:g}–{BS_DB_MAX:g} dB) = {em_values.size:,}")
    print(f"회귀식 보정: R2_corrected = (R2 - ({REG_INTERCEPT:.3f})) / {REG_SLOPE:.3f}")
    print(f"R2_corrected - EM2040 mean   = {mean_diff:.6f} dB")
    print(f"R2_corrected - EM2040 median = {median_diff:.6f} dB")
    print(f"RMSE after correction        = {rmse_after:.6f} dB")
    print(f"출력 폴더: {output_dir}")


if __name__ == "__main__":
    main()