"""
Codes/03_MMD_Change.py
======================
Label-free change detection: per-pixel kernel two-sample test (MMD) between periods of
seasonal signature features, for the water path only, the vegetation path only and jointly.

Samples   : one per Nov-Jun season (ds2000 ... ds2024), from 02_Levy_Area_MODIS.py processing
            (gap fill <= 40 days, [1,2,1] smoothing, season kept if coverage >= 0.5).
Features  : non-redundant level-<=2 signature terms of the time-augmented path (t, W, V),
            W = LSWI, V = EVI, t = 0..1 over the season (plus the levels, which a signature
            alone ignores because it is translation invariant):
              W set : mean W, dW, A(t,W)      (level, net change, timing of the water path)
              V set : mean V, dV, A(t,V)
              joint : W set + V set + A(W,V)  (A(W,V) = water-vegetation Levy area)
            A(t,X) = sum_m (tmid_m - tmid) dX_m: > 0 if X rises mainly late in the season, < 0 early.
            Features are centred / scaled globally (median, IQR/1.349) before the kernel.
Test      : MMD^2 (V-statistic) with RBF kernel, bandwidth = per-pixel median heuristic;
            p-value from B random permutations of the season labels among the pixel's valid
            seasons (exact permutation test); pixels with p <= 0.01 re-tested with 20000 permutations
            (finer p-values); Benjamini-Hochberg FDR (q) over study-area pixels,
            separately for each map. Pixels need >= MIN_SEASONS valid seasons per period.
            shape : dW, A(t,W), dV, A(t,V), A(W,V) = signature terms only (level-free). A shift of
                    the whole season (e.g. delta-wide greening) changes the levels, not these terms.
Reading   : joint significant but neither W nor V -> change in the coupling / timing only;
            W and/or V significant -> change in that path's distribution.
            joint significant, shape not -> level-only (parametric) change;
            shape significant            -> structural change of the seasonal path.
Direction : structural-change pixels classified from the change of period medians (raw units):
            rice-cycle strength R = -A(W,V); weaker cycle + less green / weaker cycle + greener /
            stronger cycle. Checked against DynamicWorld 2024 class probabilities (on disk).

Outputs (03_MMD_Change/):
  features_ds2000_2024.npy       (seasons, 7, rows, cols) float32, NaN = missing
  mmd_<P1vP2|P2vP3|P1vP3>.tif    bands p_, mmd2_, sig_ for W V joint shape (12 bands)
  change_type_summary.csv        no change / level only / structural, per comparison
  direction_summary.csv          direction classes with median feature changes
  direction_P1vP3.tif            direction class map, P1 vs P3
  direction_vs_DW2024.csv        DW 2024 class probabilities per direction class
  change_summary.csv             share of tested pixels per change category and comparison
  map_change_P1vP3.png           change categories, P1 vs P3

USAGE (21_Land_new_paper environment, from the project root):
    python Codes/03_MMD_Change.py              # synthetic checks, then the real data
    python Codes/03_MMD_Change.py --test-only  # synthetic checks only
"""

import argparse
import csv
import importlib.util
import os
import time

import numpy as np
import rasterio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "03_MMD_Change")
MASK = os.path.join(ROOT, "02_Levy_MODIS", "study_area_mask_500m.tif")

_spec = importlib.util.spec_from_file_location("levy", os.path.join(ROOT, "Codes", "02_Levy_Area_MODIS.py"))
lv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lv)                  # fill_gaps, smooth, levy_area, read_block, WINDOWS ...

SEASONS = list(range(lv.HY0, lv.HY1 + 1))     # 2000 ... 2024 (Nov s - Jun s+1)
PERIODS = {"P1": range(2000, 2008), "P2": range(2008, 2016), "P3": range(2016, 2025)}
COMPARISONS = [("P1", "P2"), ("P2", "P3"), ("P1", "P3")]
FEATURES = ["mean_W", "dW", "A_tW", "mean_V", "dV", "A_tV", "A_WV"]
SETS = {"W": [0, 1, 2], "V": [3, 4, 5], "joint": [0, 1, 2, 3, 4, 5, 6],
        "shape": [1, 2, 4, 5, 6]}          # signature only: no levels (mean_W, mean_V)
MIN_SEASONS = 5
B = 2000
Q = 0.05
BATCH = 500
SEED = 42
# second stage: pixels with p <= P_REFINE in any set are re-tested with B_REFINE fresh permutations,
# because with B = 2000 the smallest p (1/2001) is too coarse for BH over ~1e5 pixels
P_REFINE = 0.01
B_REFINE = 20000
BATCH_REFINE = 40
BW_SCALE = 1.0          # sensitivity runs only (--bw-scale)


# ---------------------------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------------------------
def season_features(W, V):
    """W, V: n x N (one season). Returns 7 x N features (NaN where coverage too low)."""
    n = W.shape[0]
    ok = ~np.isnan(W) & ~np.isnan(V)
    t = np.where(ok, np.linspace(0, 1, n)[:, None], np.nan)      # same valid points for all
    Wm, Vm = np.where(ok, W, np.nan), np.where(ok, V, np.nan)
    A_wv, dW, dV, cover = lv.levy_area(Wm, Vm)
    A_tw = lv.levy_area(t, Wm)[0]
    A_tv = lv.levy_area(t, Vm)[0]
    with np.errstate(invalid="ignore"):
        f = np.stack([np.nanmean(Wm, 0), dW, A_tw, np.nanmean(Vm, 0), dV, A_tv, A_wv])
    f[:, cover < lv.WINDOWS["novjun"][2]] = np.nan
    return f.astype("float32")


def compute_features(path):
    start, n, _, _ = lv.WINDOWS["novjun"]
    with rasterio.open(os.path.join(lv.IN_DIR, f"MODIS_EVI_8day_{lv.Y0}.tif")) as src:
        H, Wd = src.height, src.width
    F = np.full((len(SEASONS), len(FEATURES), H, Wd), np.nan, "float32")
    for r0 in range(0, H, lv.BLOCK):
        h = min(lv.BLOCK, H - r0)
        W = lv.smooth(lv.fill_gaps(lv.read_block("LSWI", r0, h)))
        V = lv.smooth(lv.fill_gaps(lv.read_block("EVI", r0, h)))
        for k, s in enumerate(SEASONS):
            i = (s - lv.Y0) * lv.NC + start
            F[k, :, r0:r0 + h] = season_features(W[i:i + n], V[i:i + n]).reshape(-1, h, Wd)
        print(f"  features rows {r0}-{r0 + h - 1}")
    np.save(path, F)
    return F


# ---------------------------------------------------------------------------------------------
# MMD permutation test (vectorised over pixels)
# ---------------------------------------------------------------------------------------------
def rbf_kernels(Z, valid):
    """Z: N x S x d (NaN rows for invalid samples). RBF kernel with median-heuristic bandwidth."""
    Z0 = np.where(valid[..., None], Z, 0.0)
    D2 = ((Z0[:, :, None, :] - Z0[:, None, :, :]) ** 2).sum(-1)               # N x S x S
    pair = valid[:, :, None] & valid[:, None, :] & ~np.eye(Z.shape[1], dtype=bool)
    # (BW_SCALE multiplies the median-heuristic sigma^2; 1.0 in the main run, see --bw-scale)
    med = np.nanmedian(np.where(pair, D2, np.nan).reshape(len(Z), -1), axis=1)
    med = np.where(med > 0, med, 1.0) * BW_SCALE
    return np.exp(-D2 / (2 * med[:, None, None]))


def mmd_perm_test(Z, in1, valid, sets, rng, n_perm=B):
    """Z: N x S x d, in1: S bool (period 1), valid: N x S bool.
    Returns dict set -> (mmd2 (N,), p (N,)). Permutations shared across feature sets."""
    N, S = valid.shape
    n1 = (valid & in1).sum(1)
    n2 = (valid & ~in1).sum(1)

    def weights(g1):                                   # g1: ... x S bool -> MMD weight vector
        return (np.where(valid & g1, 1.0, 0.0) / n1[:, None] -
                np.where(valid & ~g1, 1.0, 0.0) / n2[:, None])

    a_obs = weights(np.broadcast_to(in1, (N, S)))                               # N x S
    keys = rng.random((N, n_perm, S))
    keys[~np.broadcast_to(valid[:, None, :], keys.shape)] = np.inf             # invalid last
    rank = keys.argsort(-1).argsort(-1)
    g1 = rank < n1[:, None, None]                                               # N x B x S
    vb = valid[:, None, :]
    a_perm = (np.where(vb & g1, 1.0, 0.0) / n1[:, None, None] -
              np.where(vb & ~g1, 1.0, 0.0) / n2[:, None, None])
    out = {}
    for name, cols in sets.items():
        K = rbf_kernels(Z[:, :, cols], valid)
        stat = np.einsum("ns,nst,nt->n", a_obs, K, a_obs)
        perm = ((a_perm @ K) * a_perm).sum(-1)                                  # N x B
        p = (1 + (perm >= stat[:, None] - 1e-12).sum(1)) / (n_perm + 1)
        out[name] = (stat, p)
    return out


def bh(p, q=Q):
    """Benjamini-Hochberg: boolean array of discoveries (NaN p -> False)."""
    ok = ~np.isnan(p)
    ps = p[ok]
    order = np.argsort(ps)
    thr = q * np.arange(1, ps.size + 1) / ps.size
    passed = ps[order] <= thr
    k = passed.nonzero()[0].max() + 1 if passed.any() else 0
    sig = np.zeros(ps.size, bool)
    sig[order[:k]] = True
    out = np.zeros(p.shape, bool)
    out[ok] = sig
    return out


def storey_pi0(p, lam=0.5):
    """Storey estimate of the share of true nulls: #{p > lam} / ((1 - lam) m), capped at 1."""
    p = p[~np.isnan(p)]
    return min(1.0, float((p > lam).sum()) / ((1 - lam) * p.size))


def storey_table():
    """Estimated share of changed pixels (1 - pi0) per comparison and feature set, from the
    p-values in mmd_<comparison>.tif (no new tests). Writes storey_summary.csv."""
    rows = []
    for pa, pb in COMPARISONS:
        with rasterio.open(os.path.join(OUT, f"mmd_{pa}v{pb}.tif")) as src:
            d = list(src.descriptions)
            for k in SETS:
                p = src.read(d.index(f"p_{k}") + 1).astype(float)
                p = p[p >= 0]                                     # -9999 = not tested
                rows.append([f"{pa}v{pb}", k, p.size, round(1 - storey_pi0(p), 4)])
    with open(os.path.join(OUT, "storey_summary.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["comparison", "set", "n_tested", "share_changed_1_minus_pi0"]] + rows)
    for r in rows:
        print(f"  {r[0]}  {r[1]:6s} n={r[2]:6d}  1 - pi0 = {r[3]:.1%}")


# ---------------------------------------------------------------------------------------------
# synthetic checks
# ---------------------------------------------------------------------------------------------
def synthetic_test():
    """Null: size <= alpha. Shift: high power. Coupling-only change (A_WV shifts, all W and V
    features unchanged): detected by the joint test, not by the marginal tests."""
    rng = np.random.default_rng(SEED)
    N, S1, S2 = 1000, 8, 9
    in1 = np.r_[np.ones(S1, bool), np.zeros(S2, bool)]
    valid = rng.random((N, S1 + S2)) > 0.15                       # ~15 % missing seasons
    valid[:, :MIN_SEASONS] = True
    valid[:, S1:S1 + MIN_SEASONS] = True
    res = {}
    for case in ("null", "shift V", "coupling only", "level only"):
        Z = rng.standard_normal((N, S1 + S2, 7))
        if case == "shift V":
            Z[:, ~in1, 3] += 1.5                                  # mean V changes
        if case == "coupling only":
            Z[:, ~in1, 6] += 2.0                                  # only A_WV changes
        if case == "level only":
            Z[:, ~in1, 0] += 1.5                                  # mean W and mean V change,
            Z[:, ~in1, 3] += 1.5                                  # signature terms do not
        r = mmd_perm_test(Z, in1, valid, SETS, rng, n_perm=500)
        res[case] = {k: np.mean(p <= 0.05) for k, (_, p) in r.items()}
        print(f"  {case:14s} rejection rate at 0.05:  "
              + "  ".join(f"{k}={v:.3f}" for k, v in res[case].items()))
    assert all(v <= 0.07 for v in res["null"].values()), "test too liberal under H0"
    assert res["shift V"]["V"] > 0.5 and res["shift V"]["W"] <= 0.07   # n = 8 vs 9 seasons
    assert res["coupling only"]["joint"] > 0.5
    assert res["coupling only"]["W"] <= 0.07 and res["coupling only"]["V"] <= 0.07
    assert res["coupling only"]["shape"] > 0.5
    assert res["level only"]["joint"] > 0.5 and res["level only"]["shape"] <= 0.07
    print("synthetic MMD checks passed")


# ---------------------------------------------------------------------------------------------
def category(sW, sV, sJ):
    """0 none, 1 water path, 2 vegetation path, 3 both paths, 4 coupling/timing only."""
    c = np.zeros(sW.shape, "uint8")
    c[sW & ~sV] = 1
    c[~sW & sV] = 2
    c[sW & sV] = 3
    c[~sW & ~sV & sJ] = 4
    return c


CAT_NAMES = ["no change", "water path", "vegetation path", "both paths", "coupling/timing only"]
TYPE_NAMES = ["no change", "level only", "structural"]
DIR_NAMES = ["no structural change", "cycle weaker, less green", "cycle weaker, greener", "cycle stronger"]


def change_type(sJ, sS):
    """0 none; 1 level only (full test significant, signature-only test not); 2 structural
    (signature-only test significant: the shape of the seasonal path changed)."""
    t = np.zeros(sJ.shape, "uint8")
    t[sJ & ~sS] = 1
    t[sS] = 2
    return t


def direction(Fr, in1, valid, sS):
    """Direction of a structural change from the period medians of the raw features
    (Fr: N x S x 7, unscaled). Rice cycle strength R = -A_WV (rice: A_WV < 0).
      1 cycle weaker, less green : dR < 0, d mean_V < 0  (candidate: ponds / open water)
      2 cycle weaker, greener    : dR < 0, d mean_V >= 0 (candidate: orchards / perennials)
      3 cycle stronger           : dR > 0              (candidate: more intense rice)"""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = lambda g: np.nanmedian(np.where((valid & g)[..., None], Fr, np.nan), axis=1)  # noqa: E731
        d = m(~in1) - m(in1)                                                  # N x 7, later - earlier
    dR, dV = -d[:, 6], d[:, 3]
    out = np.zeros(len(Fr), "uint8")
    out[sS & (dR < 0) & (dV < 0)] = 1
    out[sS & (dR < 0) & (dV >= 0)] = 2
    out[sS & (dR > 0)] = 3
    return out, d


def check_direction_dw(p13, mask, year=2024):
    """Mean DynamicWorld class probability in `year` per direction class (P1 vs P3), against the
    pixels without structural change. Uses the DW files already on disk (no download)."""
    _s = importlib.util.spec_from_file_location("chk", os.path.join(ROOT, "Codes", "02b_Check_Levy.py"))
    chk = importlib.util.module_from_spec(_s)
    _s.loader.exec_module(chk)
    dw, names = chk.dw_500m(year)
    dw = dw[:, :mask.shape[0], :mask.shape[1]][:, mask]                       # classes x Npix
    rows = []
    for c, cname in enumerate(DIR_NAMES):
        sel = p13["testable"] & (p13["dirc"] == c)
        rows.append([cname, int(sel.sum())] + [round(float(np.nanmean(dw[k, sel])), 3) for k in range(len(names))])
    with open(os.path.join(OUT, f"direction_vs_DW{year}.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["direction_P1vP3", "n_pixels"] + [f"p_{n}" for n in names]] + rows)
    print(f"mean DW {year} class probability by direction class (P1 vs P3):")
    print("  " + " " * 28 + " ".join(f"{n[:8]:>8s}" for n in names))
    for r in rows:
        print(f"  {r[0]:26s}  " + " ".join(f"{v:8.3f}" for v in r[2:]))


def main():
    global OUT, COMPARISONS, BW_SCALE
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--tag", help="sensitivity run: only P1 vs P3, outputs in 03_MMD_Change/sens_<tag>/")
    ap.add_argument("--min-cover", type=float, default=None,
                    help="sensitivity: drop seasons with coverage below this (main run 0.5)")
    ap.add_argument("--p1", default=None, help="sensitivity: first period, e.g. 2001-2008")
    ap.add_argument("--p3", default=None, help="sensitivity: last period, e.g. 2017-2024")
    ap.add_argument("--bw-scale", type=float, default=1.0,
                    help="sensitivity: multiply the median-heuristic sigma^2 (main run 1.0)")
    ap.add_argument("--storey", action="store_true",
                    help="only compute the Storey shares from the saved p-value maps")
    args = ap.parse_args()
    if args.storey:
        storey_table()
        return
    print("synthetic checks:")
    synthetic_test()
    if args.test_only:
        return
    os.makedirs(OUT, exist_ok=True)
    fpath = os.path.join(OUT, "features_ds2000_2024.npy")
    cached = os.path.exists(fpath)
    F = np.load(fpath) if cached else compute_features(fpath)
    print(f"features: {F.shape} ({'loaded' if cached else 'computed'})")


    if args.tag:                                              # sensitivity run
        OUT = os.path.join(OUT, f"sens_{args.tag}")
        os.makedirs(OUT, exist_ok=True)
        COMPARISONS = [("P1", "P3")]
        rng_of = lambda s: range(int(s.split("-")[0]), int(s.split("-")[1]) + 1)  # noqa: E731
        if args.p1:
            PERIODS["P1"] = rng_of(args.p1)
        if args.p3:
            PERIODS["P3"] = rng_of(args.p3)
        BW_SCALE = args.bw_scale
        if args.min_cover is not None:
            with rasterio.open(os.path.join(lv.OUT_DIR, "coverage_ds2000_2024.tif")) as src:
                cov = src.read().astype("float32")             # seasons x rows x cols
            F = F.copy()
            F[np.broadcast_to((cov < args.min_cover)[:, None], F.shape)] = np.nan
        print(f"SENSITIVITY {args.tag}: P1 {PERIODS['P1'].start}-{PERIODS['P1'].stop - 1}, "
              f"P3 {PERIODS['P3'].start}-{PERIODS['P3'].stop - 1}, min cover {args.min_cover or 0.5}, "
              f"bandwidth x{BW_SCALE}")

    with rasterio.open(MASK) as src:
        mask, prof = src.read(1).astype(bool), src.profile.copy()
    H, Wd = mask.shape
    X = F[:, :, mask]                                         # seasons x 7 x Npix
    Fr = X.transpose(2, 0, 1)                                 # raw features, Npix x seasons x 7
    med = np.nanmedian(X, axis=(0, 2), keepdims=True)
    iqr = np.subtract(*np.nanpercentile(X, [75, 25], axis=(0, 2), keepdims=True))
    X = ((X - med) / (iqr / 1.349)).transpose(2, 0, 1)        # Npix x seasons x 7
    valid_all = ~np.isnan(X).any(-1)
    npix = X.shape[0]

    rng = np.random.default_rng(SEED)
    prof.update(dtype="float32", nodata=-9999.0, count=3 * len(SETS), compress="deflate", predictor=3)
    rows, trows, drows = [], [], []
    for pa, pb in COMPARISONS:
        idx = [SEASONS.index(s) for s in list(PERIODS[pa]) + list(PERIODS[pb])]
        in1 = np.array([SEASONS[i] in PERIODS[pa] for i in idx])
        Z, valid = X[:, idx], valid_all[:, idx]
        testable = ((valid & in1).sum(1) >= MIN_SEASONS) & ((valid & ~in1).sum(1) >= MIN_SEASONS)
        res = {k: (np.full(npix, np.nan), np.full(npix, np.nan)) for k in SETS}
        t0 = time.time()
        ids = np.nonzero(testable)[0]
        for b0 in range(0, ids.size, BATCH):
            sl = ids[b0:b0 + BATCH]
            r = mmd_perm_test(Z[sl], in1, valid[sl], SETS, rng)
            for k, (m2, p) in r.items():
                res[k][0][sl], res[k][1][sl] = m2, p
        t1 = time.time()
        ref = np.nonzero(np.any([res[k][1] <= P_REFINE for k in SETS], axis=0))[0]
        for b0 in range(0, ref.size, BATCH_REFINE):
            sl = ref[b0:b0 + BATCH_REFINE]
            r = mmd_perm_test(Z[sl], in1, valid[sl], SETS, rng, n_perm=B_REFINE)
            for k, (_, p) in r.items():
                res[k][1][sl] = p                       # same statistic, finer p-value
        print(f"  refined {ref.size} pixels with {B_REFINE} permutations, {time.time() - t1:.0f} s")
        sig = {k: bh(res[k][1]) for k in SETS}
        cat = category(sig["W"], sig["V"], sig["joint"])
        print(f"{pa} vs {pb}: {ids.size}/{npix} pixels testable, {time.time() - t0:.0f} s; "
              + ", ".join(f"sig_{k} {sig[k][testable].mean():.1%}" for k in SETS))

        bands, names = [], []
        for kind in ("p", "mmd2", "sig"):
            for k in SETS:
                v = {"p": res[k][1], "mmd2": res[k][0], "sig": sig[k].astype(float)}[kind]
                v = np.where(testable, v, -9999.0)
                img = np.full((H, Wd), -9999.0, "float32")
                img[mask] = v
                bands.append(img)
                names.append(f"{kind}_{k}")
        with rasterio.open(os.path.join(OUT, f"mmd_{pa}v{pb}.tif"), "w", **prof) as dst:
            dst.write(np.stack(bands))
            for i, n in enumerate(names, start=1):
                dst.set_band_description(i, n)
        for c, cname in enumerate(CAT_NAMES):
            rows.append([f"{pa}v{pb}", cname, int((cat[testable] == c).sum()),
                         round(float((cat[testable] == c).mean()), 4)])
        typ = change_type(sig["joint"], sig["shape"])
        dirc, dmed = direction(Fr[:, idx], in1, valid, sig["shape"])
        for c, cname in enumerate(TYPE_NAMES):
            trows.append([f"{pa}v{pb}", cname, int((typ[testable] == c).sum()),
                          round(float((typ[testable] == c).mean()), 4)])
        for c, cname in enumerate(DIR_NAMES):
            sel = testable & (dirc == c)
            drows.append([f"{pa}v{pb}", cname, int(sel.sum()), round(float(sel.sum() / testable.sum()), 4)]
                         + [round(float(np.nanmedian(dmed[sel, j])), 4) if sel.any() else "" for j in range(7)])
        if (pa, pb) == ("P1", "P3"):
            catmap = np.full((H, Wd), 255, "uint8")
            catmap[mask] = np.where(testable, cat, 254)
            dirmap = np.full((H, Wd), 255, "uint8")
            dirmap[mask] = np.where(testable, dirc, 254)
            p13 = dict(testable=testable, typ=typ, dirc=dirc)

    with open(os.path.join(OUT, "change_summary.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["comparison", "category", "n_pixels", "share_of_testable"]] + rows)
    for r in rows:
        print(f"  {r[0]}  {r[1]:22s} {r[3]:6.1%}  ({r[2]} px)")
    with open(os.path.join(OUT, "change_type_summary.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["comparison", "type", "n_pixels", "share_of_testable"]] + trows)
    with open(os.path.join(OUT, "direction_summary.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["comparison", "direction", "n_pixels", "share_of_testable"]
                                 + [f"median_d_{n}" for n in FEATURES]] + drows)
    for r in trows + drows:
        print(f"  {r[0]}  {r[1]:26s} {r[3]:6.1%}  ({r[2]} px)")
    dprof = prof.copy()
    dprof.update(dtype="uint8", nodata=255, count=1, predictor=1)
    with rasterio.open(os.path.join(OUT, "direction_P1vP3.tif"), "w", **dprof) as dst:
        dst.write(dirmap, 1)
        dst.set_band_description(1, "0 none,1 weaker-less green,2 weaker-greener,3 stronger,254 untested")
    check_direction_dw(p13, mask)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    colors = ["#e8e8e8", "#2b7bba", "#4daf4a", "#984ea3", "#ff7f00"]
    show = np.ma.masked_where(catmap >= 254, catmap)
    fig, ax = plt.subplots(figsize=(7, 7.5), constrained_layout=True)
    ax.imshow(np.where(catmap == 254, 1, np.nan), cmap=ListedColormap(["#bdbdbd"]))
    ax.imshow(show, cmap=ListedColormap(colors), vmin=-0.5, vmax=4.5, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("MMD change P1 (2000-07) vs P3 (2016-24), BH q = 0.05")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors + ["#bdbdbd"]],
              labels=CAT_NAMES + ["not testable"], loc="lower left", fontsize=8)
    fig.savefig(os.path.join(OUT, "map_change_P1vP3.png"), dpi=150)
    print("saved outputs in", OUT)


if __name__ == "__main__":
    main()
