"""
Codes/02_Levy_Area_MODIS.py
===========================
Hydro-phenological Levy area from MODIS 8-day LSWI (water, W) and EVI (vegetation, V).

For every 500 m pixel and every season s (window, see WINDOWS):
  novjun (default): 1 Nov s -> 30 Jun s+1, 30 composites, kept if coverage >= 0.5
                    (rainy season Jul-Oct is mostly cloud-masked in MODIS)
  full            : 1 May s -> 30 Apr s+1, 46 composites, kept if coverage >= 0.6

    A_s = 1/2 * sum_m [ (W_{m-1} - W_0) * dV_m  -  (V_{m-1} - V_0) * dW_m ]

  A > 0 : water (LSWI) leads vegetation (EVI)
  A < 0 : vegetation leads water. Observed for rice: EVI peaks ~2 composites before LSWI in
          every crop cycle (LSWI mostly tracks canopy water), so rice gives A < 0 and more
          crops per season give a larger |A|.
  A ~ 0 : no ordered loop (e.g. permanent water / shrimp ponds, or contemporaneous
          co-movement, which the Levy area ignores; Cartea et al. Prop. 2.1)
  Note: A(LSWI - EVI, EVI) = A(LSWI, EVI) (bilinear, antisymmetric), so using the
  flood signal LSWI - EVI as W would give the same result.

Pre-processing (per pixel, on the continuous 2000-2025 series):
  1. nodata -> missing; values / 10000
  2. linear interpolation of gaps of <= MAX_GAP composites (5 = 40 days); longer gaps stay missing
  3. light [1,2,1]/4 smoothing where both neighbours exist
  4. a composite is used only if W and V both exist; across remaining (long) gaps the path is
     joined by a straight chord (= piecewise-linear path through the valid points)
  5. A_s is kept only if coverage (valid composites / window length) >= the window's minimum

Outputs (02_Levy_MODIS/, float32, nodata -9999, same 500 m grid as the MODIS files;
tag "ds" = novjun, band "ds2000" = Nov 2000 - Jun 2001; tag "hy" = full, "hy2000" = May 2000 - Apr 2001):
  levy_area_<tag>2000_2024.tif   A_s
  dW_<tag>2000_2024.tif          level-1 signature: W_end - W_start
  dV_<tag>2000_2024.tif          level-1 signature: V_end - V_start
  coverage_<tag>2000_2024.tif    fraction of the window's composites with W and V
Checks printed: synthetic sign test (must pass), An Giang rice vs Ca Mau shrimp pixels.

USAGE (21_Land_new_paper environment, from the project root; quick-look map: 02b_Check_Levy.py):
    python Codes/02_Levy_Area_MODIS.py                 # Nov-Jun (main)
    python Codes/02_Levy_Area_MODIS.py --window full   # May-Apr (secondary)
"""

import argparse

import os

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_DIR = os.path.join(ROOT, "01_GEE_Download", "modis")
OUT_DIR = os.path.join(ROOT, "02_Levy_MODIS")

Y0, Y1 = 2000, 2025          # MODIS files on disk
NC = 46                      # composites per year (DOY 1, 9, ..., 361)
# name: (band index of first composite, number of composites, min coverage, file tag)
WINDOWS = {"novjun": (38, 30, 0.5, "ds"),    # DOY 305 (1 Nov) -> DOY 177 (~30 Jun) next year
           "full": (15, 46, 0.6, "hy")}      # DOY 121 (1 May) -> DOY 113 next year
HY0, HY1 = Y0, Y1 - 1        # seasons whose window ends inside the data (2000 ... 2024)
MAX_GAP = 5                  # composites (40 days)
NODATA = -9999.0
BLOCK = 100                  # rows per processing block

CHECK_PIXELS = {"An Giang rice": (105.25, 10.45), "Ca Mau shrimp": (105.10, 9.05)}


def fill_gaps(x, max_gap=MAX_GAP):
    """Linear interpolation along axis 0 of NaN runs of length <= max_gap (x: T x N)."""
    T = x.shape[0]
    ok = ~np.isnan(x)
    t = np.arange(T)[:, None]
    prev = np.maximum.accumulate(np.where(ok, t, -1), axis=0)               # last valid index
    nxt = np.minimum.accumulate(np.where(ok, t, T)[::-1], axis=0)[::-1]     # next valid index
    gap = (~ok) & (prev >= 0) & (nxt < T) & (nxt - prev - 1 <= max_gap)
    cols = np.broadcast_to(np.arange(x.shape[1]), x.shape)
    p, n = np.clip(prev, 0, T - 1), np.clip(nxt, 0, T - 1)
    xp, xn = x[p, cols], x[n, cols]
    w = (t - prev) / np.maximum(nxt - prev, 1)
    out = x.copy()
    out[gap] = (xp + w * (xn - xp))[gap]
    return out


def smooth(x):
    """[1,2,1]/4 along axis 0 where both neighbours exist; elsewhere unchanged."""
    out = x.copy()
    s = (x[:-2] + 2 * x[1:-1] + x[2:]) / 4
    inner = out[1:-1]
    inner[~np.isnan(s)] = s[~np.isnan(s)]
    return out


def levy_area(W, V):
    """Levy area, level-1 increments and coverage of the paths (W, V): T x N, NaN = missing.
    Missing points are skipped, i.e. the path runs straight between valid points."""
    T, N = W.shape
    ok = ~np.isnan(W) & ~np.isnan(V)
    t = np.arange(T)[:, None]
    cols = np.broadcast_to(np.arange(N), W.shape)
    last = np.maximum.accumulate(np.where(ok, t, -1), axis=0)     # last valid index up to t
    first = np.where(ok.any(0), ok.argmax(0), 0)
    W0, V0 = W[first, np.arange(N)], V[first, np.arange(N)]
    # previous valid point strictly before t
    prev = np.vstack([np.full((1, N), -1), last[:-1]])
    use = ok & (prev >= 0)
    pi = np.clip(prev, 0, T - 1)
    Wp, Vp = W[pi, cols], V[pi, cols]
    term = (Wp - W0) * (V - Vp) - (Vp - V0) * (W - Wp)
    A = 0.5 * np.where(use, term, 0.0).sum(0)
    lastv = np.clip(last[-1], 0, T - 1)
    dW = W[lastv, np.arange(N)] - W0
    dV = V[lastv, np.arange(N)] - V0
    cover = ok.mean(0)
    return A, dW, dV, cover


def synthetic_test():
    """W = sin(t), V = sin(t - lag): A > 0 if W leads, < 0 if V leads, ~0 if in phase,
    and a shared common factor plus noise without lag gives ~0. Also with gaps."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 2 * np.pi, NC)[:, None]
    lag = np.pi / 4
    common = np.sin(t) + 0.05 * rng.standard_normal((NC, 1))
    W = np.hstack([np.sin(t), np.sin(t - lag), np.sin(t), common])
    V = np.hstack([np.sin(t - lag), np.sin(t), np.sin(t), common])
    A, *_ = levy_area(W, V)
    expect = np.pi * np.sin(lag)                     # analytic: closed loop, signed area
    assert abs(A[0] - expect) < 0.05 * expect, (A[0], expect)
    assert abs(A[1] + expect) < 0.05 * expect, A[1]
    assert abs(A[2]) < 1e-9 and abs(A[3]) < 1e-9, A[2:]
    Wg = W.copy()
    Wg[10:13, 0] = np.nan                            # 3-composite gap -> filled, area nearly unchanged
    Ag, *_ = levy_area(fill_gaps(Wg), V)
    assert abs(Ag[0] - A[0]) < 0.05 * expect, (Ag[0], A[0])
    print(f"synthetic test passed: W leads {A[0]:+.3f} (analytic {expect:+.3f}), "
          f"V leads {A[1]:+.3f}, in phase {A[2]:+.1e}, common factor {A[3]:+.1e}, gap {Ag[0]:+.3f}")


def read_block(index, r0, h):
    """Continuous series T x (h*w) for rows r0:r0+h of all years."""
    arrs = []
    for y in range(Y0, Y1 + 1):
        with rasterio.open(os.path.join(IN_DIR, f"MODIS_{index}_8day_{y}.tif")) as src:
            a = src.read(window=((r0, r0 + h), (0, src.width))).astype("float32")
            a[a == src.nodata] = np.nan
            arrs.append(a.reshape(NC, -1) / 10000.0)
    return np.concatenate(arrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", choices=list(WINDOWS), default="novjun")
    start, n, min_cover, tag = WINDOWS[ap.parse_args().window]
    synthetic_test()
    os.makedirs(OUT_DIR, exist_ok=True)
    with rasterio.open(os.path.join(IN_DIR, f"MODIS_EVI_8day_{Y0}.tif")) as src:
        prof, H, Wd = src.profile.copy(), src.height, src.width
    nhy = HY1 - HY0 + 1
    res = {k: np.full((nhy, H, Wd), NODATA, "float32") for k in ("levy_area", "dW", "dV", "coverage")}

    for r0 in range(0, H, BLOCK):
        h = min(BLOCK, H - r0)
        W = smooth(fill_gaps(read_block("LSWI", r0, h)))
        V = smooth(fill_gaps(read_block("EVI", r0, h)))
        for k, hy in enumerate(range(HY0, HY1 + 1)):
            s = (hy - Y0) * NC + start
            A, dW, dV, cov = levy_area(W[s:s + n], V[s:s + n])
            keep = cov >= min_cover
            for name, v in (("levy_area", A), ("dW", dW), ("dV", dV)):
                res[name][k, r0:r0 + h] = np.where(keep, v, NODATA).reshape(h, Wd)
            res["coverage"][k, r0:r0 + h] = cov.reshape(h, Wd)
        print(f"rows {r0}-{r0 + h - 1} done")

    prof.update(dtype="float32", count=nhy, nodata=NODATA, compress="deflate", predictor=3)
    for name, arr in res.items():
        path = os.path.join(OUT_DIR, f"{name}_{tag}{HY0}_{HY1}.tif")
        with rasterio.open(path, "w", **prof) as dst:
            dst.write(arr)
            for i, hy in enumerate(range(HY0, HY1 + 1), start=1):
                dst.set_band_description(i, f"{tag}{hy}")
        print(f"saved {path}")

    # --- check pixels -----------------------------------------------------------------------
    A = np.where(res["levy_area"] == NODATA, np.nan, res["levy_area"])
    with rasterio.open(os.path.join(OUT_DIR, f"levy_area_{tag}{HY0}_{HY1}.tif")) as src:
        for label, (lon, lat) in CHECK_PIXELS.items():
            xs, ys = warp_transform("EPSG:4326", src.crs, [lon], [lat])
            r, c = src.index(xs[0], ys[0])
            a = A[:, r, c]
            print(f"{label:15s} ({lon}E {lat}N): median A = {np.nanmedian(a):+.4f}  "
                  f"[{np.nanmin(a):+.4f}, {np.nanmax(a):+.4f}]  "
                  f"years with data {np.sum(~np.isnan(a))}/{nhy}")
    valid = ~np.isnan(A)
    print(f"pixel-years with A: {valid.mean():.1%}; A percentiles 5/50/95: "
          f"{np.nanpercentile(A, [5, 50, 95]).round(4).tolist()}")


if __name__ == "__main__":
    main()
