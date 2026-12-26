"""
Codes/05_Validate_JRC_DW.py
===========================
Label-free validation of the change classes of 03_MMD_Change.py (P1 2000-07 vs P3 2016-24) with
independent products already on disk (no download):

  JRC Global Surface Water yearly history 2000-2021 (Landsat): share of each 500 m pixel that is
      seasonal or permanent water in a year (fraction of observed 30 m pixels).
  Dynamic World annual mean class probabilities 2016 and 2025 (Sentinel-2).

Groups: no change, level only, and the three directions of shape change
(cycle weaker & less green, cycle weaker & greener, cycle stronger).

Outputs (05_Validate/):
  jrc_water_by_group.csv     group, year, n_pixels, mean seasonal / permanent / total water fraction
  validation_summary.csv     per group: JRC water 2000-02 and 2019-21, DW 2016 and 2025 (water,
                             trees, crops, built, flooded vegetation) and their changes
  fig_jrc_water_by_group.png

USAGE (21_Land_new_paper environment, from the project root):
    python Codes/05_Validate_JRC_DW.py
"""

import csv
import importlib.util
import os
import warnings

import numpy as np
import rasterio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(ROOT, "01_GEE_Download")
CH = os.path.join(ROOT, "03_MMD_Change")
OUT = os.path.join(ROOT, "05_Validate")

_s = importlib.util.spec_from_file_location("mmd", os.path.join(ROOT, "Codes", "03_MMD_Change.py"))
mc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(mc)

JRC_YEARS = list(range(2000, 2022))
DW_CLASSES = ["water", "trees", "crops", "built", "flooded_vegetation"]
GROUPS = ["no change", "level only", "cycle weaker, less green", "cycle weaker, greener", "cycle stronger"]
COLORS = ["#9e9e9e", "#f4a259", "#8c510a", "#1b7837", "#2166ac"]


def block_mean(a, k=5):
    """(bands, H, W) on the 100 m grid -> 500 m grid; NaN-aware mean of k x k blocks."""
    nb, h, w = a.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a.reshape(nb, h // k, k, w // k, k), axis=(2, 4))


def read_100m(path, names=None, scale=1.0):
    with rasterio.open(path) as src:
        idx = [list(src.descriptions).index(n) + 1 for n in names] if names else None
        a = src.read(idx).astype("float32")
        a[a == src.nodata] = np.nan
    return block_mean(a / scale)


def groups(mask):
    """Group code per 500 m pixel (-1 = not tested / outside)."""
    with rasterio.open(os.path.join(CH, "mmd_P1vP3.tif")) as src:
        d = list(src.descriptions)
        sJ = src.read(d.index("sig_joint") + 1)
        sS = src.read(d.index("sig_shape") + 1)
    with rasterio.open(os.path.join(CH, "direction_P1vP3.tif")) as src:
        dirc = src.read(1)
    g = np.full(mask.shape, -1, "int8")
    tested = mask & (sJ >= 0)
    g[tested & (sJ == 0) & (sS == 0)] = 0                     # no change
    g[tested & (sJ == 1) & (sS == 0)] = 1                     # level only
    for c in (1, 2, 3):                                       # shape change, by direction
        g[tested & (sS == 1) & (dirc == c)] = c + 1
    return g


def main():
    os.makedirs(OUT, exist_ok=True)
    with rasterio.open(mc.MASK) as src:
        mask = src.read(1).astype(bool)
    g = groups(mask)

    names = [f"{k}_{y}" for y in JRC_YEARS for k in ("seasonal", "permanent")]
    jrc = read_100m(os.path.join(DL, "jrc", "JRC_yearly_water_2000_2021.tif"), names, 1000.0)
    jrc = jrc.reshape(len(JRC_YEARS), 2, *mask.shape)                  # years x (seas, perm) x H x W
    dw = {y: read_100m(os.path.join(DL, "dw", f"DW_annual_{y}.tif"), [f"p_{c}" for c in DW_CLASSES], 100.0)
          for y in (2016, 2025)}

    rows, series = [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, gname in enumerate(GROUPS):
            sel = g == k
            s = np.nanmean(jrc[:, 0][:, sel], 1)
            p = np.nanmean(jrc[:, 1][:, sel], 1)
            series[gname] = s + p
            for i, y in enumerate(JRC_YEARS):
                rows.append([gname, y, int(sel.sum()), round(float(s[i]), 4), round(float(p[i]), 4),
                             round(float(s[i] + p[i]), 4)])
    with open(os.path.join(OUT, "jrc_water_by_group.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["group", "year", "n_pixels", "seasonal", "permanent", "total"]] + rows)

    summ = []
    hdr = ["group", "n_pixels", "jrc_water_2000_02", "jrc_water_2019_21", "jrc_change"]
    for c in DW_CLASSES:
        hdr += [f"dw_{c}_2016", f"dw_{c}_2025", f"dw_{c}_change"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, gname in enumerate(GROUPS):
            sel = g == k
            w0, w1 = np.nanmean(series[gname][:3]), np.nanmean(series[gname][-3:])
            r = [gname, int(sel.sum()), round(w0, 4), round(w1, 4), round(w1 - w0, 4)]
            for j in range(len(DW_CLASSES)):
                a, b = np.nanmean(dw[2016][j][sel]), np.nanmean(dw[2025][j][sel])
                r += [round(float(a), 3), round(float(b), 3), round(float(b - a), 3)]
            summ.append(r)
    with open(os.path.join(OUT, "validation_summary.csv"), "w", newline="") as f:
        csv.writer(f).writerows([hdr] + summ)
    for r in summ:
        print(f"  {r[0]:26s} n={r[1]:6d}  JRC water {r[2]:.3f} -> {r[3]:.3f}  | DW 2016->2025 "
              + "  ".join(f"{c[:5]} {r[5 + 3 * j]:.2f}->{r[6 + 3 * j]:.2f}" for j, c in enumerate(DW_CLASSES)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for gname, col in zip(GROUPS, COLORS):
        ax.plot(JRC_YEARS, series[gname], color=col, lw=2, marker="o", ms=3, label=gname.replace("level only", "shift only"))

    def spread(y, gap=0.024):
        """Label positions near y, at least `gap` apart."""
        order = np.argsort(y)
        pos = np.array(y, float)
        for a, b in zip(order[:-1], order[1:]):
            pos[b] = max(pos[b], pos[a] + gap)
        return pos

    # averages of 2000-02 and 2019-21 written at both ends of each line
    y0 = [float(np.nanmean(series[g][:3])) for g in GROUPS]
    y1 = [float(np.nanmean(series[g][-3:])) for g in GROUPS]
    x0, x1 = JRC_YEARS[0], JRC_YEARS[-1]
    for ys, x, dx, ha, head in ((y0, x0, -0.6, "right", "mean\n2000–02"), (y1, x1, 0.6, "left", "mean\n2019–21")):
        pos = spread(ys)
        for v, p, col in zip(ys, pos, COLORS):
            ax.annotate(f"{v:.2f}", (x, v), (x + dx, p), color=col, fontsize=8, ha=ha, va="center",
                        fontweight="bold", arrowprops=dict(arrowstyle="-", color=col, lw=0.6))
        ax.text(x + dx, pos.max() + 0.03, head, fontsize=7, color="#555555", ha=ha, va="bottom")
    ax.set_xlim(x0 - 3.2, x1 + 3.2)
    ax.set_ylabel("Water fraction (JRC, seasonal + permanent)")
    ax.set_xticks(range(2000, 2022, 4))
    ax.grid(color="#eeeeee", lw=0.6)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    ax.set_title("Surface water by change group, P1 vs P3 classes", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_jrc_water_by_group.png"), dpi=200, facecolor="white")
    print("saved outputs in", OUT)


if __name__ == "__main__":
    main()
