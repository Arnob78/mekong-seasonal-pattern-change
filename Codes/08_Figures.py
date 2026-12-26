"""
Codes/08_Figures.py
===================
Figures for the manuscript (no new data, no GEE):

  fig_study_area.png          WorldCover 2021 dominant class (100 m) in the study area, province
                              outlines and names, graticule and scale bar
  fig_levy_concept.png        what the Levy area A(W, V) measures: (a) mean Nov-Jun EVI and LSWI of a
                              rice class, (b) the paths in the (LSWI, EVI) plane for a rice class,
                              a class that left rice and a shrimp-pond pixel, with the signed area
  fig_levy_maps.png           median A(W, V) of the seasons of P1 and P3 and their difference
  fig_change_maps_P1vP3.png   type and direction of change (as 04) with provinces, graticule, scale

Outputs in 08_Figures/ (copied to Submission/Land_manuscript/figures/ by hand or by --copy).
USAGE (21_Land_new_paper environment, from the project root):
    python Codes/08_Figures.py [--copy]
"""

import csv
import importlib.util
import json
import os
import shutil
import sys
import warnings

import numpy as np
import rasterio
from rasterio.warp import transform, transform_geom

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Polygon, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "08_Figures")
MS_FIG = os.path.join(ROOT, "Submission", "Land_manuscript", "figures")
CH = os.path.join(ROOT, "03_MMD_Change")
PROV = os.path.join(ROOT, "01_GEE_Download", "aoi", "provinces_GAUL2015.geojson")
STATIC100 = os.path.join(ROOT, "01_GEE_Download", "static", "static_100m.tif")
PROFILES = os.path.join(ROOT, "04_Class_Profiles", "profiles_by_direction.csv")
DPI = 300


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "Codes", file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lv = load("levy", "02_Levy_Area_MODIS.py")
mc = load("mmd", "03_MMD_Change.py")

with rasterio.open(mc.MASK) as _s:
    MASK = _s.read(1).astype(bool)
    TR, CRS = _s.transform, _s.crs
    H, W = MASK.shape
EXTENT = (TR.c, TR.c + W * TR.a, TR.f + H * TR.e, TR.f)          # left, right, bottom, top (m)


# ---------------------------------------------------------------- map helpers
def provinces():
    gj = json.load(open(PROV, encoding="utf-8"))
    out = []
    for ft in gj["features"]:
        g = transform_geom("EPSG:4326", CRS.to_string(), ft["geometry"])
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        out.append((ft["properties"]["ADM1_NAME"].replace(" city", ""), polys))
    return out


PROVS = provinces()
LABEL_SHIFT = {"Can Tho": (0, 6000), "Vinh Long": (-3000, 0), "Hau Giang": (0, -4000)}


def draw_provinces(ax, labels=False, lw=0.5, color="#333333"):
    for name, polys in PROVS:
        big = max((p[0] for p in polys), key=len)
        for p in polys:
            r = np.asarray(p[0])
            ax.plot(r[:, 0], r[:, 1], color=color, lw=lw)
        if labels:
            r = np.asarray(big)
            dx, dy = LABEL_SHIFT.get(name, (0, 0))
            ax.text(r[:, 0].mean() + dx, r[:, 1].mean() + dy, name, fontsize=6.5, ha="center", va="center",
                    color="black", bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.6))


def graticule(ax, step=0.5):
    """Lon/lat ticks on the UTM axes (ticks placed where the graticule meets the frame)."""
    l, r, b, t = EXTENT
    lon0, lat0 = transform(CRS, "EPSG:4326", [l, r, l, r], [b, b, t, t])
    lons = np.arange(np.ceil(min(lon0) / step) * step, max(lon0) + 1e-9, step)
    lats = np.arange(np.ceil(min(lat0) / step) * step, max(lat0) + 1e-9, step)
    xt, yt = [], []
    for lo in lons:
        x, _ = transform("EPSG:4326", CRS, [lo], [np.mean(lat0)])
        if l < x[0] < r:
            xt.append((x[0], lo))
    for la in lats:
        _, y = transform("EPSG:4326", CRS, [np.mean(lon0)], [la])
        if b < y[0] < t:
            yt.append((y[0], la))
    for lo in lons:                                   # light graticule lines
        la = np.linspace(min(lat0), max(lat0), 50)
        x, y = transform("EPSG:4326", CRS, [lo] * 50, la)
        ax.plot(x, y, color="#999999", lw=0.3, ls=":", zorder=0.5)
    for la in lats:
        lo = np.linspace(min(lon0), max(lon0), 50)
        x, y = transform("EPSG:4326", CRS, lo, [la] * 50)
        ax.plot(x, y, color="#999999", lw=0.3, ls=":", zorder=0.5)
    ax.set_xticks([v for v, _ in xt], [f"{v:.1f}°E" for _, v in xt], fontsize=7)
    ax.set_yticks([v for v, _ in yt], [f"{v:.1f}°N" for _, v in yt], fontsize=7)
    ax.set_xlim(l, r)
    ax.set_ylim(b, t)


def scalebar(ax, km=50):
    l, r, b, t = EXTENT
    x0, y0 = r - (r - l) * 0.05 - km * 1000, b + (t - b) * 0.04
    for i in range(2):
        ax.add_patch(Rectangle((x0 + i * km * 500, y0), km * 500, 2500, fc="black" if i == 0 else "white",
                               ec="black", lw=0.6, zorder=5))
    for i, v in enumerate((0, km // 2, km)):
        ax.text(x0 + i * km * 500, y0 + 4000, str(v), fontsize=6.5, ha="center", va="bottom", zorder=5)
    ax.text(x0 + km * 1000 + 3000, y0 + 1200, "km", fontsize=6.5, va="center", zorder=5)
    ax.annotate("N", xy=(x0 + km * 500, y0 + 30000), xytext=(x0 + km * 500, y0 + 14000), fontsize=8,
                ha="center", arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8), zorder=5)


def base_axes(ax):
    ax.set_aspect("equal")
    graticule(ax)
    draw_provinces(ax)
    scalebar(ax)


# ---------------------------------------------------------------- 1. study area
WC = [("wc2021_tree_frac", "Tree cover", "#1a9641"), ("wc2021_crop_frac", "Cropland", "#f2e35b"),
      ("wc2021_built_frac", "Built-up", "#d7191c"), ("wc2021_water_frac", "Water", "#2c7bb6"),
      ("wc2021_wetland_frac", "Herbaceous wetland", "#7fcdbb"), ("wc2021_mangrove_frac", "Mangroves", "#016c59"),
      ("wc2021_grass_frac", "Grass, shrub, bare", "#c2a5cf")]


def fig_study_area():
    with rasterio.open(STATIC100) as s:
        d = list(s.descriptions)
        fr = []
        for b, _, _ in WC:
            a = s.read(d.index(b) + 1).astype("float32")
            if b == "wc2021_grass_frac":
                for extra in ("wc2021_shrub_frac", "wc2021_bare_frac"):
                    a = a + s.read(d.index(extra) + 1).astype("float32")
            fr.append(a)
        nod = s.nodata
    fr = np.stack(fr)
    if nod is not None:
        fr[fr == nod] = np.nan
    if np.nanmax(fr) > 1.5:                                           # stored as percent or x1000
        fr = fr / (100.0 if np.nanmax(fr) <= 100 else 1000.0)
    dom = np.nanargmax(np.where(np.isnan(fr), -1, fr), axis=0).astype(float)
    m100 = np.repeat(np.repeat(MASK, 5, 0), 5, 1)
    dom[~m100 | np.all(np.isnan(fr), 0)] = np.nan
    fig, ax = plt.subplots(figsize=(6.6, 7.0))
    ax.imshow(dom, cmap=ListedColormap([c for _, _, c in WC]), vmin=-0.5, vmax=len(WC) - 0.5,
              extent=EXTENT, interpolation="nearest")
    base_axes(ax)
    draw_provinces(ax, labels=True)
    dv = dom[m100][~np.isnan(dom[m100])]                     # classified cells of the study area
    shares = [np.mean(dv == k) for k in range(len(WC))]
    # largest-remainder rounding so that the legend percentages add up to exactly 100
    raw = 100 * np.array(shares)
    pct = np.floor(raw).astype(int)
    pct[np.argsort(raw - pct)[::-1][:100 - pct.sum()]] += 1
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color=c) for _, _, c in WC],
              labels=[f"{n} ({v}%)" for (_, n, _), v in zip(WC, pct)],
              loc="lower right", bbox_to_anchor=(0.99, 0.13), fontsize=7, frameon=True, title="ESA WorldCover 2021", title_fontsize=7)
    ax.text(0.02, 0.02, "South China Sea", transform=ax.transAxes, fontsize=7, style="italic", color="#2c7bb6")
    ax.text(0.02, 0.60, "Gulf of\nThailand", transform=ax.transAxes, fontsize=7, style="italic", color="#2c7bb6")
    ax.text(0.30, 0.97, "Cambodia", transform=ax.transAxes, fontsize=7, style="italic", color="#555555")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_study_area.png"), dpi=DPI, facecolor="white")
    plt.close(fig)
    print("study area: dominant class shares", {n: round(float(s), 4) for (_, n, _), s in zip(WC, shares)}, "legend %", pct.tolist(), "sum", int(pct.sum()))


# ---------------------------------------------------------------- 2. Levy-area concept
def season_curves(row, col, season):
    """Gap-filled, smoothed Nov-Jun LSWI and EVI of one pixel and season (as in 02/03)."""
    st, nc = lv.WINDOWS["novjun"][:2]
    i = (season - lv.Y0) * lv.NC + st
    out = []
    for idx in ("LSWI", "EVI"):
        x = lv.smooth(lv.fill_gaps(lv.read_block(idx, row, 1)))[:, col]
        out.append(x[i:i + nc])
    return out


def lonlat_rc(lon, lat):
    x, y = transform("EPSG:4326", CRS, [lon], [lat])
    return rasterio.transform.rowcol(TR, x[0], y[0])


def pick_left_rice():
    """Pixel of the class 'cycle weaker, greener' with the clearest loss of the rice loop:
    largest P1 loop (median A most negative) among pixels whose P3 median |A| < 0.002 and that
    have >= 7 valid seasons in each period. Returns (row, col, P1 season, P3 season)."""
    F = np.load(os.path.join(CH, "features_ds2000_2024.npy"), mmap_mode="r")
    A = np.asarray(F[:, mc.FEATURES.index("A_WV")])
    with rasterio.open(os.path.join(CH, "direction_P1vP3.tif")) as s:
        d = s.read(1)
    seasons = np.array(mc.SEASONS)
    in1 = np.isin(seasons, list(mc.PERIODS["P1"]))
    in3 = np.isin(seasons, list(mc.PERIODS["P3"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m1, m3 = np.nanmedian(A[in1], 0), np.nanmedian(A[in3], 0)
    n1, n3 = (~np.isnan(A[in1])).sum(0), (~np.isnan(A[in3])).sum(0)
    ok = (d == 2) & (n1 >= 7) & (n3 >= 7) & (np.abs(m3) < 0.002)
    score = np.where(ok, m1, np.inf)
    r, c = np.unravel_index(np.argmin(score), score.shape)
    s1 = seasons[in1][np.nanargmin(np.abs(A[in1, r, c] - m1[r, c]))]       # season closest to the median
    s3 = seasons[in3][np.nanargmin(np.abs(A[in3, r, c] - m3[r, c]))]
    print(f"left-rice pixel row {r} col {c}: median A P1 {m1[r, c]:+.4f} (season {s1}), "
          f"P3 {m3[r, c]:+.4f} (season {s3})")
    return r, c, int(s1), int(s3)


def fig_levy_concept():
    rr, rc_ = lonlat_rc(*lv.CHECK_PIXELS["An Giang rice"])
    sr, sc = lonlat_rc(*lv.CHECK_PIXELS["Ca Mau shrimp"])
    lr, lc, s1, s3 = pick_left_rice()
    RICE_SEASON, POND_SEASON = 2005, 2020
    paths = [(f"Rice, An Giang ({RICE_SEASON}/{(RICE_SEASON + 1) % 100:02d})", *season_curves(rr, rc_, RICE_SEASON), "#2166ac"),
             (f"Left rice, before ({s1}/{(s1 + 1) % 100:02d})", *season_curves(lr, lc, s1), "#74c476"),
             (f"Left rice, after ({s3}/{(s3 + 1) % 100:02d})", *season_curves(lr, lc, s3), "#00441b"),
             (f"Shrimp pond, Ca Mau ({POND_SEASON}/{(POND_SEASON + 1) % 100:02d})", *season_curves(sr, sc, POND_SEASON), "#8c510a")]
    st, nc = lv.WINDOWS["novjun"][:2]
    doy = [((st + k) % lv.NC) * 8 + 1 for k in range(nc)]
    tl = {305: "Nov", 1: "Jan", 57: "Mar", 121: "May"}

    fig, ax = plt.subplots(1, 4, figsize=(14, 3.9), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1]))
    _, w, v, _ = paths[0]
    a = ax[0]
    a.plot(v, color="#1b7837", lw=2, label="EVI (vegetation)")
    a.plot(w, color="#2166ac", lw=2, label="LSWI (water)")
    a.set_xticks([k for k in range(nc) if doy[k] in tl], [tl[doy[k]] for k in range(nc) if doy[k] in tl])
    a.set_ylabel("Index value")
    a.set_title(f"(a) {paths[0][0]}", loc="left", fontsize=9)
    a.legend(frameon=False, fontsize=7.5, loc="upper left")
    a.grid(color="#eeeeee", lw=0.6)

    allw = np.concatenate([p[1] for p in paths])
    allv = np.concatenate([p[2] for p in paths])
    xl = (np.nanmin(allw) - 0.03, np.nanmax(allw) + 0.03)
    yl = (np.nanmin(allv) - 0.05, np.nanmax(allv) + 0.05)
    groups = [("(b) Rice", [0]), ("(c) Pixel that left rice", [1, 2]), ("(d) Shrimp pond", [3])]
    for a, (title, idx) in zip(ax[1:], groups):
        for i in idx:
            name, w, v, c = paths[i]
            A, _, _, _ = lv.levy_area(w[:, None], v[:, None])
            ok = ~np.isnan(w) & ~np.isnan(v)
            w, v = w[ok], v[ok]
            a.add_patch(Polygon(np.column_stack([w, v]), closed=True, fc=c, alpha=0.18, ec="none"))
            a.plot(w, v, color=c, lw=1.6, label=f"{name.split(', ', 1)[-1] if i == 0 else name}\nA = {A[0]:+.3f}")
            a.plot([w[0], w[-1]], [v[0], v[-1]], color=c, lw=0.8, ls=":")
            a.plot(w[0], v[0], "o", color=c, ms=4)
            for k in (len(w) // 4, len(w) // 2):
                a.annotate("", xy=(w[k + 1], v[k + 1]), xytext=(w[k], v[k]),
                           arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2))
            print(f"concept: {name:34s} A = {A[0]:+.4f}")
        a.set_xlim(*xl)
        a.set_ylim(*yl)
        a.set_xlabel("LSWI (water)")
        if a is ax[1]:
            a.set_ylabel("EVI (vegetation)")
        else:
            a.set_yticklabels([])
        a.set_title(title, loc="left", fontsize=9)
        a.legend(frameon=False, fontsize=7, loc="upper left")
        a.grid(color="#eeeeee", lw=0.6)
    ax[3].text(0.98, 0.03, "dot: 1 November\ndotted: chord to end of June\nA < 0: clockwise loop",
               transform=ax[3].transAxes, fontsize=6.5, ha="right", va="bottom")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_levy_concept.png"), dpi=DPI, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 3. Levy-area maps
def fig_levy_maps():
    F = np.load(os.path.join(CH, "features_ds2000_2024.npy"), mmap_mode="r")
    A = np.asarray(F[:, mc.FEATURES.index("A_WV")])                              # seasons x H x W
    med = {}
    for p in ("P1", "P3"):
        sel = np.isin(mc.SEASONS, list(mc.PERIODS[p]))
        x = A[sel]
        n = (~np.isnan(x)).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmedian(x, 0)
        m[(n < 5) | ~MASK] = np.nan
        med[p] = m
    d = med["P3"] - med["P1"]
    lim = float(np.nanpercentile(np.abs(np.concatenate([med["P1"][MASK], med["P3"][MASK]])), 98))
    dl = float(np.nanpercentile(np.abs(d[MASK]), 98))
    fig, ax = plt.subplots(1, 3, figsize=(13, 5.2), constrained_layout=True)
    for a, img, title, l_, cmap in ((ax[0], med["P1"], "(a) Median A(W, V), P1 2000–07", lim, "PuOr"),
                                    (ax[1], med["P3"], "(b) Median A(W, V), P3 2016–24", lim, "PuOr"),
                                    (ax[2], d, "(c) Difference P3 − P1", dl, "RdBu")):
        im = a.imshow(img, cmap=cmap, norm=TwoSlopeNorm(0, -l_, l_), extent=EXTENT, interpolation="nearest")
        base_axes(a)
        a.set_title(title, loc="left", fontsize=9)
        cb = fig.colorbar(im, ax=a, shrink=0.75, orientation="horizontal", pad=0.06)
        cb.ax.tick_params(labelsize=7)
    fig.savefig(os.path.join(OUT, "fig_levy_maps.png"), dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    v1, v3 = med["P1"][MASK], med["P3"][MASK]
    ok = ~np.isnan(v1) & ~np.isnan(v3)
    print(f"levy maps: median A P1 {np.median(v1[ok]):+.4f}  P3 {np.median(v3[ok]):+.4f}; "
          f"share A<0 P1 {np.mean(v1[ok] < 0):.1%}  P3 {np.mean(v3[ok] < 0):.1%}; "
          f"share more negative {np.mean(d[MASK][ok] < 0):.1%}; colour limits {lim:.4f} / {dl:.4f}")


# ---------------------------------------------------------------- 4. change maps
def fig_change_maps():
    with rasterio.open(os.path.join(CH, "mmd_P1vP3.tif")) as s:
        dsc = list(s.descriptions)
        sJ, sS = s.read(dsc.index("sig_joint") + 1), s.read(dsc.index("sig_shape") + 1)
    with rasterio.open(os.path.join(CH, "direction_P1vP3.tif")) as s:
        dirmap = s.read(1)
    tested = MASK & (sJ >= 0)
    typ = np.full((H, W), np.nan)
    typ[tested] = mc.change_type(sJ[tested] == 1, sS[tested] == 1)
    dmap = np.where(MASK & (dirmap < 254), dirmap, np.nan).astype(float)
    untested = np.where(MASK & ~tested, 1.0, np.nan)
    cols_d = ["#e8e8e8", "#8c510a", "#1b7837", "#2166ac"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 6.0), constrained_layout=True)
    for a, img, cols, names, title in (
            (ax[0], typ, ["#e8e8e8", "#fdb863", "#5e3c99"], ["no change", "shift only", "pattern change"], "(a) Type of change"),
            (ax[1], dmap, cols_d, ["no pattern change"] + mc.DIR_NAMES[1:], "(b) Direction of pattern change")):
        a.imshow(untested, cmap=ListedColormap(["#bdbdbd"]), extent=EXTENT, interpolation="nearest")
        a.imshow(img, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(cols) - 0.5, extent=EXTENT,
                 interpolation="nearest")
        base_axes(a)
        a.set_title(title, loc="left", fontsize=10)
        a.legend(handles=[Rectangle((0, 0), 1, 1, color=c) for c in cols + ["#bdbdbd"]],
                 labels=list(names) + ["not tested"], loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3,
                 fontsize=8, frameon=False)
    fig.savefig(os.path.join(OUT, "fig_change_maps_P1vP3.png"), dpi=DPI, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    fig_study_area()
    fig_levy_concept()
    fig_levy_maps()
    fig_change_maps()
    if "--copy" in sys.argv:
        for f in ("fig_study_area.png", "fig_levy_concept.png", "fig_levy_maps.png", "fig_change_maps_P1vP3.png"):
            shutil.copy(os.path.join(OUT, f), os.path.join(MS_FIG, f))
        print("copied to", MS_FIG)
    print("saved outputs in", OUT)


if __name__ == "__main__":
    main()
