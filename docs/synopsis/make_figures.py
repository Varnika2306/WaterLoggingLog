"""Figures for the synopsis, drawn from the project's own data. Run from the repo root:

    .venv\\Scripts\\python docs\\synopsis\\make_figures.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import rasterio.mask

import config
from pipeline import labels

OUT = Path(__file__).resolve().parent / "figures"
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e3e2de", "#ffffff"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "figure.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(OUT / name, dpi=230, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", name)


def study_area(wards, pts, flood):
    """Left: official flood points and primary drains. Right: flood complaints per ward."""
    drains = gpd.read_file(labels.OPENCITY / "swd_primary.kml").to_crs(config.CRS_METRIC)
    wm = wards.to_crs(config.CRS_METRIC)
    wm["complaints"] = wm.ward.map(flood.groupby("ward").size()).fillna(0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.75))
    wm.plot(ax=a, color="#f3f3f0", edgecolor="#d0cfca", linewidth=0.35)
    drains.plot(ax=a, color=BLUE, linewidth=0.9, alpha=0.85)
    a.scatter(pts.geometry.x, pts.geometry.y, s=9, color=ORANGE, edgecolor="white", linewidth=0.4, zorder=3)
    a.plot([], [], color=BLUE, lw=1.2, label="Primary stormwater drains (BBMP)")
    a.scatter([], [], s=14, color=ORANGE, edgecolor="white", linewidth=0.4, label=f"Official flood points ({len(pts)})")
    a.legend(loc="upper left", bbox_to_anchor=(0, 0.0), frameon=False, fontsize=7.5, handlelength=1.4,
             borderaxespad=0, ncol=2, columnspacing=1.2)
    wm.plot(ax=b, column="complaints", cmap="Blues", edgecolor="white", linewidth=0.3, vmin=0,
            legend=True, legend_kwds={"shrink": 0.55, "pad": 0.01, "label": "Flood complaints, 2020 to mid-2025"})
    for name in wm.nlargest(3, "complaints").itertuples():
        c = name.geometry.representative_point()
        b.annotate(f"{name.ward} ({int(name.complaints)})", (c.x, c.y), fontsize=7, ha="center", color=INK,
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    for ax in (a, b):
        ax.set_axis_off()
        ax.set_aspect("equal")
    fig.tight_layout(w_pad=0.5, rect=(0, 0.02, 1, 0.93))
    fig.text(0.01, 0.955, "(a) Where BBMP says it floods", fontsize=9.5, fontweight="semibold")
    fig.text(0.52, 0.955, "(b) Where residents report it", fontsize=9.5, fontweight="semibold")
    save(fig, "fig_study_area.png")


def complaints_timeline(flood):
    daily = flood.groupby("date").size().reindex(pd.date_range(labels.FIRST_DAY, labels.LAST_DAY), fill_value=0)
    fig, ax = plt.subplots(figsize=(7.1, 1.85))
    ax.vlines(daily.index, 0, daily.values, color=BLUE, linewidth=0.7)
    for day, count in daily.nlargest(3).items():
        ax.annotate(f"{day:%d %b %Y}\n{count} complaints", (day, count), xytext=(-6, 0), textcoords="offset points",
                    ha="right", va="top", fontsize=7.5, color=INK)
    ax.set_ylabel("Flood complaints per day")
    ax.set_ylim(0, daily.max() * 1.05)
    ax.set_xlim(daily.index[0], daily.index[-1])
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "fig_complaints_timeline.png")


def stage2_chart():
    t = pd.read_csv(config.OUT_DIR / "stage2_metrics.csv").set_index("model")
    rows = [("Rain rule (2-day total)", "rule: 2-day rain total", False),
            ("Rain only, logistic regression", "rain only (logistic)", False),
            ("Rain + ward terrain + flood points", "rain + ward terrain + BBMP flood points", True),
            ("+ drain complaints (30 days)", "+ drain complaints, last 30 days", True)]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.95), sharey=True)
    for ax, (col, title) in zip(axes, [("auc", "Overall skill (AUC)"),
                                       ("within_day_auc", "Picking the right wards on flood days")]):
        vals = [t.loc[key, col] for _, key, _ in rows][::-1]
        colors = [BLUE if ours else "#b9b8b2" for *_, ours in rows][::-1]
        bars = ax.barh([r[0] for r in rows][::-1], vals, color=colors, height=0.62)
        ax.axvline(0.5, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.text(0.494, -0.52, "chance", fontsize=7, color=MUTED, ha="right", va="center")
        for bar, v in zip(bars, vals):
            ax.text(max(v, 0.5) + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=8, color=INK)
        ax.set_xlim(0.3, 0.92)
        ax.set_title(title, fontsize=9, loc="left", color=INK, pad=6, fontweight="semibold")
        ax.set_ylim(-0.75, len(rows) - 0.45)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_stage2.png")


def susceptibility_map(wards, pts):
    wm = wards.to_crs(config.CRS_METRIC)
    city = wm.union_all()
    with rasterio.open(config.PROCESSED_DIR / "terrain_score.tif") as src:
        arr, tf = rasterio.mask.mask(src, [city], crop=True, filled=False)
    arr = arr[0]
    extent = [tf.c, tf.c + tf.a * arr.shape[1], tf.f + tf.e * arr.shape[0], tf.f]
    fig, ax = plt.subplots(figsize=(3.45, 3.6))
    im = ax.imshow(arr, cmap="Blues", extent=extent, vmin=20, vmax=100)
    wm.dissolve("zone").boundary.plot(ax=ax, color="#7a7974", linewidth=0.5)
    ax.scatter(pts.geometry.x, pts.geometry.y, s=7, color=ORANGE, edgecolor="white", linewidth=0.35, zorder=3,
               label="Official flood points")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.02), frameon=False, fontsize=7.5, borderaxespad=0, handletextpad=0.2)
    cb = fig.colorbar(im, ax=ax, shrink=0.55, pad=0.01)
    cb.set_label("Terrain susceptibility score (0 to 100)")
    cb.outline.set_visible(False)
    ax.set_axis_off()
    save(fig, "fig_susceptibility.png")


def cover_map(wards, pts):
    """Hero image for the cover: drains and official flood points on a dark city outline."""
    drains = pd.concat([gpd.read_file(labels.OPENCITY / f"swd_{k}.kml")[["geometry"]].assign(kind=k)
                        for k in ("secondary", "primary")]).to_crs(config.CRS_METRIC)
    wm = wards.to_crs(config.CRS_METRIC)
    navy = "#0f2a4d"
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    fig.patch.set_alpha(0)
    wm.plot(ax=ax, color="#17396a", edgecolor="#2b5390", linewidth=0.35)
    drains[drains.kind == "secondary"].plot(ax=ax, color="#5d9be0", linewidth=0.45, alpha=0.7)
    drains[drains.kind == "primary"].plot(ax=ax, color="#9cc6f5", linewidth=1.1)
    ax.scatter(pts.geometry.x, pts.geometry.y, s=11, color=ORANGE, edgecolor=navy, linewidth=0.4, zorder=3)
    ax.set_axis_off()
    ax.set_aspect("equal")
    fig.savefig(OUT / "fig_cover.png", dpi=230, bbox_inches="tight", pad_inches=0.05, transparent=True)
    plt.close(fig)
    print("wrote fig_cover.png")


def main():
    OUT.mkdir(exist_ok=True)
    wards, pts = labels.wards(), labels.flood_points(merge_m=0)
    g = labels.grievances()
    flood = g[g["sub"].eq(labels.FLOOD_SUBCAT)]
    study_area(wards, pts, flood)
    complaints_timeline(flood)
    stage2_chart()
    susceptibility_map(wards, pts)
    cover_map(wards, pts)
    daily = flood.groupby("date").size()
    print("flood complaints", len(flood), "| top days", daily.nlargest(3).to_dict())
    print("top wards", flood.ward.value_counts().head(3).to_dict(), "| points", len(pts))


if __name__ == "__main__":
    main()
