"""
Codes/06_Baseline_Comparison.py
===============================
What would a standard greening / change test find, and how does it relate to the level-only and
structural classes of 03_MMD_Change.py (P1 2000-07 vs P3 2016-24)?

Baselines on the seasonal mean EVI (Nov-Jun, feature mean_V of 03_MMD_Change.py), per pixel:
  B1  Welch t-test, P1 vs P3 seasons (same pixels and valid seasons as the kernel tests)
  B2  Mann-Kendall trend test over all seasons 2000-2024 (>= 10 valid seasons) with the
      Theil-Sen slope; normal approximation without tie or autocorrelation correction
Both with Benjamini-Hochberg FDR q = 0.05 (same function as 03).

Outputs (06_Baseline/):
  baseline_vs_groups.csv   per group of 03/05 (no change, level only, three directions):
                           pixels, share significant up / down in B1 and B2, median Theil-Sen slope
  baseline_summary.csv     overall shares and the composition of the baseline detections
  baseline_P1vP3.tif       p_t, sig_t (+1 up, -1 down, 0), p_mk, sig_mk, sen_slope (per decade)

USAGE (21_Land_new_paper environment, from the project root):
    python Codes/06_Baseline_Comparison.py
"""

import csv
import importlib.util
import os
import warnings

import numpy as np
import rasterio
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CH = os.path.join(ROOT, "03_MMD_Change")
OUT = os.path.join(ROOT, "06_Baseline")


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "Codes", file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mc = load("mmd", "03_MMD_Change.py")
va = load("val", "05_Validate_JRC_DW.py")
GROUPS = va.GROUPS
MIN_MK = 10


def welch(a, b):
    """Row-wise Welch t-test with NaNs ignored. a: N x n1, b: N x n2 -> p (N,), mean difference b - a."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        n1, n2 = (~np.isnan(a)).sum(1), (~np.isnan(b)).sum(1)
        m1, m2 = np.nanmean(a, 1), np.nanmean(b, 1)
        v1, v2 = np.nanvar(a, 1, ddof=1), np.nanvar(b, 1, ddof=1)
        se2 = v1 / n1 + v2 / n2
        t = (m2 - m1) / np.sqrt(se2)
        df = se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        p = 2 * stats.t.sf(np.abs(t), df)
    p[~np.isfinite(p)] = np.nan
    return p, m2 - m1


def mann_kendall(Y, x):
    """Row-wise Mann-Kendall test and Theil-Sen slope. Y: N x T with NaNs, x: T (years)."""
    i, j = np.triu_indices(len(x), 1)
    d = Y[:, j] - Y[:, i]                                   # N x pairs
    ok = ~np.isnan(d)
    S = np.where(ok, np.sign(d), 0).sum(1)
    n = (~np.isnan(Y)).sum(1)
    var = n * (n - 1) * (2 * n + 5) / 18.0
    z = np.where(S > 0, S - 1, np.where(S < 0, S + 1, 0)) / np.sqrt(np.where(var > 0, var, np.nan))
    p = 2 * stats.norm.sf(np.abs(z))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        slope = np.nanmedian(np.where(ok, d / (x[j] - x[i]), np.nan), axis=1)
    p[n < MIN_MK] = np.nan
    slope[n < MIN_MK] = np.nan
    return p, slope


def main():
    os.makedirs(OUT, exist_ok=True)
    F = np.load(os.path.join(CH, "features_ds2000_2024.npy"))
    with rasterio.open(mc.MASK) as src:
        mask = src.read(1).astype(bool)
        prof = src.profile.copy()
    EVI = F[:, mc.FEATURES.index("mean_V")][:, mask].T                     # N x 25 seasons
    seasons = np.array(mc.SEASONS, float)
    in1 = np.isin(mc.SEASONS, list(mc.PERIODS["P1"]))
    in3 = np.isin(mc.SEASONS, list(mc.PERIODS["P3"]))

    g = va.groups(mask)[mask]
    tested = g >= 0                                                         # pixels tested by 03 (P1 vs P3)

    p_t, diff = welch(EVI[:, in1], EVI[:, in3])
    p_t[~tested] = np.nan
    sig_t = mc.bh(p_t) * np.sign(diff)
    p_mk, slope = mann_kendall(EVI, seasons)
    p_mk[~tested] = np.nan
    sig_mk = mc.bh(p_mk) * np.sign(slope)

    rows = []
    for k, gname in enumerate(GROUPS):
        sel = g == k
        rows.append([gname, int(sel.sum()),
                     round(float((sig_t[sel] > 0).mean()), 4), round(float((sig_t[sel] < 0).mean()), 4),
                     round(float((sig_mk[sel] > 0).mean()), 4), round(float((sig_mk[sel] < 0).mean()), 4),
                     round(float(np.nanmedian(slope[sel]) * 10), 4),
                     round(float(np.nanmedian(diff[sel])), 4)])
    with open(os.path.join(OUT, "baseline_vs_groups.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["group", "n_pixels", "t_up", "t_down", "mk_up", "mk_down",
                                  "median_sen_slope_per_decade", "median_dEVI_P3_minus_P1"]] + rows)

    summ = []
    for name, sig in (("Welch t-test P1 vs P3", sig_t), ("Mann-Kendall 2000-2024", sig_mk)):
        det = tested & (sig != 0)
        line = [name, int(tested.sum()), round(float(det.sum() / tested.sum()), 4),
                round(float((sig[tested] > 0).mean()), 4), round(float((sig[tested] < 0).mean()), 4)]
        line += [round(float((g[det] == k).mean()), 4) for k in range(len(GROUPS))]
        struct = tested & (g >= 2)
        line.append(round(float((sig[struct] == 0).mean()), 4))            # structural change missed
        summ.append(line)
    with open(os.path.join(OUT, "baseline_summary.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["baseline", "n_tested", "share_significant", "share_up", "share_down"]
                                 + [f"detections_in_{x.replace(', ', '_').replace(' ', '_')}" for x in GROUPS]
                                 + ["structural_not_detected"]] + summ)

    print("baseline detections (share of tested pixels) and their composition by group of 03:")
    for s in summ:
        print(f"  {s[0]:24s} sig {s[2]:.1%} (up {s[3]:.1%}, down {s[4]:.1%}) | "
              + ", ".join(f"{GROUPS[k]} {s[5 + k]:.1%}" for k in range(len(GROUPS)))
              + f" | structural change not detected {s[-1]:.1%}")
    print("per group: t up/down, MK up/down, Sen slope per decade, median dEVI")
    for r in rows:
        print(f"  {r[0]:26s} n={r[1]:6d}  t {r[2]:.1%}/{r[3]:.1%}  MK {r[4]:.1%}/{r[5]:.1%}  "
              f"slope {r[6]:+.4f}  dEVI {r[7]:+.4f}")

    H, W = mask.shape
    bands = []
    for v in (p_t, sig_t, p_mk, sig_mk, slope * 10):
        img = np.full((H, W), -9999.0, "float32")
        img[mask] = np.where(np.isnan(v), -9999.0, v)
        bands.append(img)
    prof.update(dtype="float32", nodata=-9999.0, count=5, compress="deflate")
    with rasterio.open(os.path.join(OUT, "baseline_P1vP3.tif"), "w", **prof) as dst:
        dst.write(np.stack(bands))
        for i, n in enumerate(["p_t", "sig_t", "p_mk", "sig_mk", "sen_slope_per_decade"], start=1):
            dst.set_band_description(i, n)
    print("saved outputs in", OUT)


if __name__ == "__main__":
    main()
