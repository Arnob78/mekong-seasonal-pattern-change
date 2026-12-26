"""
Codes/04_Class_Profiles.py
==========================
What the change classes of 03_MMD_Change.py look like (label-free evidence, no new data).

1. Mean seasonal profiles: for each direction class of P1 (2000-07) vs P3 (2016-24), the mean
   Nov-Jun curve of EVI and LSWI (gap-filled and smoothed as in 02/03) in P1 and in P3, with the
   interquartile band across pixels.
2. Maps: change type (no change / shift only / pattern change) and direction of pattern change.

Inputs : 01_GEE_Download/modis/*, 02_Levy_MODIS/study_area_mask_500m.tif,
         03_MMD_Change/direction_P1vP3.tif, 03_MMD_Change/mmd_P1vP3.tif
Outputs (04_Class_Profiles/):
  profiles_by_direction.csv   class, period, index, composite, doy, n_pixels, mean, q25, q75
  fig_profiles_by_direction.png
  fig_change_maps_P1vP3.png

USAGE (21_Land_new_paper environment, from the project root):
    python Codes/04_Class_Profiles.py
"""

import csv
import importlib.util
import os

import numpy as np
import rasterio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "04_Class_Profiles")
CH = os.path.join(ROOT, "03_MMD_Change")


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "Codes", file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lv = load("levy", "02_Levy_Area_MODIS.py")
mc = load("mmd", "03_MMD_Change.py")

START, NCOMP = lv.WINDOWS["novjun"][:2]
CLASSES = ["no pattern change"] + mc.DIR_NAMES[1:]   # 0 none, 1 weaker-less green, 2 weaker-greener, 3 stronger
COLORS = ["#9e9e9e", "#8c510a", "#1b7837", "#2166ac"]
SAMPLE = 3000                                # pixels per class kept for the quartiles
SEED = 42


def read_tif(path, band=1):
    with rasterio.open(path) as src:
        if isinstance(band, str):
            band = list(src.descriptions).index(band) + 1
        return src.read(band)


def period_curves(W, V, seasons):
    """W, V: (years*NC) x N. Mean over the seasons of the Nov-Jun window -> 2 x NCOMP x N."""
    out = np.full((2, NCOMP, W.shape[1]), np.nan, "float32")
    stack = []
    for s in seasons:
        i = (s - lv.Y0) * lv.NC + START
        stack.append(np.stack([W[i:i + NCOMP], V[i:i + NCOMP]]))
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[:] = np.nanmean(np.stack(stack), axis=0)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    mask = read_tif(mc.MASK).astype(bool)
    dirmap = read_tif(os.path.join(CH, "direction_P1vP3.tif"))
    H, Wd = dirmap.shape
    rng = np.random.default_rng(SEED)

    # pixel sample per class (all pixels of the small classes)
    keep = np.zeros((H, Wd), bool)
    for c in range(len(CLASSES)):
        ids = np.flatnonzero(mask & (dirmap == c))
        keep.flat[rng.choice(ids, min(SAMPLE, ids.size), replace=False)] = True

    curves = {p: [] for p in ("P1", "P3")}
    cls = []
    for r0 in range(0, H, lv.BLOCK):
        h = min(lv.BLOCK, H - r0)
        sel = keep[r0:r0 + h].ravel()
        if not sel.any():
            continue
        W = lv.smooth(lv.fill_gaps(lv.read_block("LSWI", r0, h)))[:, sel]
        V = lv.smooth(lv.fill_gaps(lv.read_block("EVI", r0, h)))[:, sel]
        for p in curves:
            curves[p].append(period_curves(W, V, mc.PERIODS[p]))
        cls.append(dirmap[r0:r0 + h].ravel()[sel])
        print(f"  rows {r0}-{r0 + h - 1}: {sel.sum()} pixels")
    cls = np.concatenate(cls)
    curves = {p: np.concatenate(v, axis=2) for p, v in curves.items()}      # 2 x NCOMP x Nsample

    doy = [((START + k) % lv.NC) * 8 + 1 for k in range(NCOMP)]
    rows, stats = [], {}
    for c, cname in enumerate(CLASSES):
        for p in curves:
            for j, idx in enumerate(("LSWI", "EVI")):
                x = curves[p][j][:, cls == c]
                with np.errstate(invalid="ignore"):
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        m = np.nanmean(x, 1)
                        q1, q3 = np.nanpercentile(x, [25, 75], axis=1)
                stats[(c, p, idx)] = (m, q1, q3)
                for k in range(NCOMP):
                    rows.append([cname, p, idx, k, doy[k], int((cls == c).sum()),
                                 round(float(m[k]), 4), round(float(q1[k]), 4), round(float(q3[k]), 4)])
    with open(os.path.join(OUT, "profiles_by_direction.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["class", "period", "index", "composite", "doy", "n_pixels",
                                  "mean", "q25", "q75"]] + rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    # ---- figure 1: profiles ------------------------------------------------------------------
    x = np.arange(NCOMP)
    ticks = [k for k in range(NCOMP) if doy[k] in (305, 1, 57, 121, 177) or k == 0]
    tlab = {305: "1 Nov", 1: "1 Jan", 57: "26 Feb", 121: "1 May", 177: "26 Jun"}
    fig, ax = plt.subplots(2, len(CLASSES), figsize=(12, 5.6), sharex=True, sharey="row")
    for c, cname in enumerate(CLASSES):
        n = int((cls == c).sum())
        for j, idx in enumerate(("EVI", "LSWI")):
            a = ax[j, c]
            for p, ls, alpha in (("P1", "--", 0.12), ("P3", "-", 0.22)):
                m, q1, q3 = stats[(c, p, idx)]
                a.fill_between(x, q1, q3, color=COLORS[c], alpha=alpha, lw=0)
                a.plot(x, m, ls, color=COLORS[c], lw=1.8, label=f"{p} ({'2000-07' if p == 'P1' else '2016-24'})")
            a.grid(color="#eeeeee", lw=0.6)
            if c == 0:
                a.set_ylabel(idx)
        ax[0, c].set_title(f"{cname}\n(n = {n} sampled px)", fontsize=9)
        ax[1, c].set_xticks(ticks, [tlab.get(doy[k], "") for k in ticks], fontsize=8)
    ax[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Mean Nov-Jun profiles by direction of pattern change, P1 (dashed) vs P3 (solid); "
                 "band = interquartile range", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_profiles_by_direction.png"), dpi=200, facecolor="white")
    plt.close(fig)

    # ---- figure 2: maps ----------------------------------------------------------------------
    sJ = read_tif(os.path.join(CH, "mmd_P1vP3.tif"), "sig_joint")
    sS = read_tif(os.path.join(CH, "mmd_P1vP3.tif"), "sig_shape")
    typ = np.full((H, Wd), np.nan)
    tested = mask & (sJ >= 0)
    typ[tested] = mc.change_type(sJ[tested] == 1, sS[tested] == 1)
    dmap = np.where(mask & (dirmap < 254), dirmap, np.nan).astype(float)
    untested = np.where(mask & ~tested, 1.0, np.nan)
    fig, ax = plt.subplots(1, 2, figsize=(11, 6.2), constrained_layout=True)
    for a, img, cols, names, title in (
            (ax[0], typ, ["#e8e8e8", "#fdb863", "#5e3c99"], ["no change", "shift only", "pattern change"], "(a) Type of change"),
            (ax[1], dmap, ["#e8e8e8"] + COLORS[1:], CLASSES, "(b) Direction of pattern change")):
        a.imshow(untested, cmap=ListedColormap(["#bdbdbd"]), interpolation="nearest")
        a.imshow(img, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(cols) - 0.5, interpolation="nearest")
        a.set_xticks([]), a.set_yticks([])
        a.set_title(title, loc="left")
        a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in cols + ["#bdbdbd"]],
                 labels=list(names) + ["not testable"], loc="lower left", fontsize=8, frameon=True)
    fig.suptitle("P1 (2000-07) vs P3 (2016-24), kernel two-sample tests, BH q = 0.05", fontsize=10)
    fig.savefig(os.path.join(OUT, "fig_change_maps_P1vP3.png"), dpi=200, facecolor="white")
    plt.close(fig)
    print("saved outputs in", OUT)


if __name__ == "__main__":
    main()
