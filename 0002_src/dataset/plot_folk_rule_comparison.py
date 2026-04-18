from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "0001_data"
RESULT_ROOT = PROJECT_ROOT / "0004_results_mid"
OUT_DIR = RESULT_ROOT / "rule_validation"

ALL_SAMPLES_CSV = DATA_ROOT / "2024_all_samples.csv"
RULE_I_CSV = RESULT_ROOT / "training_dataset_rule_I.csv"
RULE_II_CSV = RESULT_ROOT / "training_dataset_rule_II.csv"

OUT_RULE_I_PLOT = OUT_DIR / "folk_rule_I_plot.png"
OUT_RULE_II_PLOT = OUT_DIR / "folk_rule_II_plot.png"
OUT_DIFF_PLOT = OUT_DIR / "folk_rule_difference_plot.png"
OUT_CROSSTAB = OUT_DIR / "rule_I_vs_rule_II_crosstab.csv"
OUT_SUMMARY = OUT_DIR / "rule_label_change_summary.csv"

REQUIRED_SAMPLE_COLS = ["SAMPLE", "GRAVEL(%)", "SAND(%)", "SILT(%)", "CLAY(%)"]


def validate_required_columns(df: pd.DataFrame, required: list[str], path: Path) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")


def load_rule_dataset(path: Path, rule_label_col: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Rule dataset not found: {path}")
    df = pd.read_csv(path)
    validate_required_columns(df, REQUIRED_SAMPLE_COLS + [rule_label_col], path)
    out = df[REQUIRED_SAMPLE_COLS + [rule_label_col]].copy()
    out[rule_label_col] = out[rule_label_col].astype(str)
    return out


def to_ternary_xy(gravel: pd.Series, sand: pd.Series, mud: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    total = gravel + sand + mud
    total = total.replace(0, np.nan)
    g = gravel / total
    s = sand / total
    m = mud / total

    x = s + 0.5 * g
    y = (np.sqrt(3.0) / 2.0) * g
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(m)
    return x[valid].to_numpy(), y[valid].to_numpy()


def draw_folk_triangle(ax: plt.Axes) -> None:
    triangle_x = [0.0, 1.0, 0.5, 0.0]
    triangle_y = [0.0, 0.0, np.sqrt(3.0) / 2.0, 0.0]
    ax.plot(triangle_x, triangle_y, color="black", linewidth=1.2)
    ax.text(-0.03, -0.03, "Mud", fontsize=10)
    ax.text(1.01, -0.03, "Sand", fontsize=10, ha="right")
    ax.text(0.5, np.sqrt(3.0) / 2.0 + 0.02, "Gravel", fontsize=10, ha="center")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, np.sqrt(3.0) / 2.0 + 0.07)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_rule_colored(df: pd.DataFrame, label_col: str, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    draw_folk_triangle(ax)

    mud = df["SILT(%)"] + df["CLAY(%)"]
    x, y = to_ternary_xy(df["GRAVEL(%)"], df["SAND(%)"], mud)

    valid_mask = np.isfinite(df["GRAVEL(%)"]) & np.isfinite(df["SAND(%)"]) & np.isfinite(mud)
    plot_df = df.loc[valid_mask, [label_col]].copy().reset_index(drop=True)
    plot_df["x"] = x
    plot_df["y"] = y

    classes = sorted(plot_df[label_col].unique())
    cmap = plt.get_cmap("tab10")
    color_map = {cls: cmap(i % 10) for i, cls in enumerate(classes)}

    for cls in classes:
        part = plot_df[plot_df[label_col] == cls]
        ax.scatter(
            part["x"],
            part["y"],
            s=26,
            alpha=0.75,
            color=color_map[cls],
            edgecolor="none",
            label=cls,
        )

    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_rule_difference(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    draw_folk_triangle(ax)

    mud = df["SILT(%)"] + df["CLAY(%)"]
    x, y = to_ternary_xy(df["GRAVEL(%)"], df["SAND(%)"], mud)
    valid_mask = np.isfinite(df["GRAVEL(%)"]) & np.isfinite(df["SAND(%)"]) & np.isfinite(mud)

    plot_df = df.loc[valid_mask, ["label_rule_I", "label_rule_II"]].copy().reset_index(drop=True)
    plot_df["x"] = x
    plot_df["y"] = y
    plot_df["is_diff"] = plot_df["label_rule_I"] != plot_df["label_rule_II"]
    plot_df["transition"] = plot_df["label_rule_I"] + " -> " + plot_df["label_rule_II"]

    same_df = plot_df[~plot_df["is_diff"]]
    ax.scatter(
        same_df["x"],
        same_df["y"],
        s=18,
        alpha=0.35,
        color="lightgray",
        edgecolor="none",
        label="No label change",
    )

    diff_df = plot_df[plot_df["is_diff"]]
    if not diff_df.empty:
        transitions = sorted(diff_df["transition"].unique())
        cmap = plt.get_cmap("tab10")
        for i, tr in enumerate(transitions):
            part = diff_df[diff_df["transition"] == tr]
            ax.scatter(
                part["x"],
                part["y"],
                s=42,
                alpha=0.9,
                color=cmap(i % 10),
                edgecolor="black",
                linewidth=0.35,
                label=tr,
            )

    ax.set_title("Folk Diagram: Rule I vs Rule II label differences")
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not ALL_SAMPLES_CSV.exists():
        print(f"[WARN] Optional reference sample CSV not found: {ALL_SAMPLES_CSV}")

    rule_i_df = load_rule_dataset(RULE_I_CSV, "label_rule_I")
    rule_ii_df = load_rule_dataset(RULE_II_CSV, "label_rule_II")

    merged = rule_i_df.merge(
        rule_ii_df[["SAMPLE", "label_rule_II"]],
        on="SAMPLE",
        how="inner",
        validate="one_to_one",
    )

    crosstab = pd.crosstab(
        merged["label_rule_I"],
        merged["label_rule_II"],
        rownames=["rule_I"],
        colnames=["rule_II"],
    )
    crosstab.to_csv(OUT_CROSSTAB, encoding="utf-8-sig")

    n_total = int(len(merged))
    n_changed = int((merged["label_rule_I"] != merged["label_rule_II"]).sum())
    change_ratio = float(n_changed / n_total) if n_total > 0 else np.nan

    summary_df = pd.DataFrame(
        [
            {
                "n_valid_samples_total": n_total,
                "n_label_changed_ruleI_vs_ruleII": n_changed,
                "label_change_ratio": change_ratio,
            }
        ]
    )
    summary_df.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")

    plot_rule_colored(
        merged,
        label_col="label_rule_I",
        title="Folk Diagram colored by Rule I",
        output_path=OUT_RULE_I_PLOT,
    )
    plot_rule_colored(
        merged,
        label_col="label_rule_II",
        title="Folk Diagram colored by Rule II",
        output_path=OUT_RULE_II_PLOT,
    )
    plot_rule_difference(
        merged,
        output_path=OUT_DIFF_PLOT,
    )

    print(f"[OK] Saved: {OUT_RULE_I_PLOT}")
    print(f"[OK] Saved: {OUT_RULE_II_PLOT}")
    print(f"[OK] Saved: {OUT_DIFF_PLOT}")
    print(f"[OK] Saved: {OUT_CROSSTAB}")
    print(f"[OK] Saved: {OUT_SUMMARY}")
    print(f"[INFO] n_valid_samples_total = {n_total}")
    print(f"[INFO] n_label_changed_ruleI_vs_ruleII = {n_changed}")
    print(f"[INFO] label_change_ratio = {change_ratio:.4f}")


if __name__ == "__main__":
    main()
