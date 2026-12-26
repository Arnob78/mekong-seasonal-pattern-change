"""
Codes/02b_Check_Levy.py
=======================
Label-free sanity check of the Levy area from 02_Levy_Area_MODIS.py against independent
land-cover products (no GEE calls; everything on the 500 m grid):

  * WorldCover 2021 class fractions (static_500m.tif): "pure" pixels = one class >= PURE
  * Dynamic World 2021 mean class probabilities, aggregated 100 m -> 500 m (5 x 5 mean):
    "pure" pixels = one class mean probability >= PURE_DW
  * Levy area = mean of seasons ds2020 and ds2021 (Nov 2020 - Jun 2022), study area only

Expected if the method works: cropland (mostly rice) clearly negative; water (incl. shrimp
ponds) and built-up ~ 0; trees (orchards, mangrove) in between.

Outputs (02_Levy_MODIS/):
  check_levy_by_class.csv     median / IQR / n of A per class and product
  quicklook_levy_ds.png       mean A ds2000-04 | ds2020-24 | difference (blue < 0 < red)
  study_area_mask_500m.tif    1 = inside the 118 study districts

USAGE (21_Land_new_paper environment, from the project root):
    python Codes/02b_Check_Levy.py
"""

import csv
import json
import os
import warnings

import numpy as np
import rasterio
import rasterio.features
from PIL import Image
from rasterio.warp import transform_geom

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(ROOT, "01_GEE_Download")
OUT = os.path.join(ROOT, "02_Levy_MODIS")
LEVY = os.path.join(OUT, "levy_area_ds2000_2024.tif")
PURE = 0.8                                 # WorldCover: class fraction
PURE_DW = 0.5                              # DW: probabilities are soft, rarely >= 0.8
CHECK_SEASONS = ("ds2020", "ds2021")       # bracket the 2021 land-cover maps


def read_masked(path, bands=None):
    with rasterio.open(path) as src:
        a = src.read(bands, masked=True).astype("float64")
        return a.filled(np.nan), src


def study_mask(ref):
    gj = json.load(open(os.path.join(DL, "aoi", "districts_GAUL2015.geojson"), encoding="utf-8"))
    shapes = [(transform_geom("EPSG:4326", ref.crs, f["geometry"]), 1) for f in gj["features"]]
    return rasterio.features.rasterize(shapes, out_shape=(ref.height, ref.width),
                                       transform=ref.transform).astype(bool)


def dw_500m(year):
    """Mean DW class probabilities (0-1) on the 500 m grid: 5 x 5 block mean of the 100 m file."""
    with rasterio.open(os.path.join(DL, "dw", f"DW_annual_{year}.tif")) as src:
        names = [d for d in src.descriptions if d.startswith("p_")]
        a = src.read([src.descriptions.index(n) + 1 for n in names], masked=True).astype("float64") / 100
    nb, h, w = a.shape
    k = 5
    return a.reshape(nb, h // k, k, w // k, k).mean(axis=(2, 4)).filled(np.nan), [n[2:] for n in names]


def class_stats(A, frac, names, product, rows, pure):
    for i, n in enumerate(names):
        a = A[(frac[i] >= pure) & ~np.isnan(A)]
        if a.size < 30:
            continue
        q1, med, q3 = np.percentile(a, [25, 50, 75])
        rows.append([product, n, a.size, round(med, 4), round(q1, 4), round(q3, 4)])
        print(f"  {product:16s} {n:20s} n={a.size:6d}  median A = {med:+.4f}  IQR [{q1:+.4f}, {q3:+.4f}]")


def diverging_png(panels, path, lim):
    """Side-by-side panels, blue (<0) - white (0) - red (>0), grey = no data."""
    tiles = []
    for p in panels:
        x = np.clip(np.nan_to_num(p / lim), -1, 1)
        r = np.where(x > 0, 1.0, 1 + x)
        b = np.where(x < 0, 1.0, 1 - x)
        g = 1 - np.abs(x)
        rgb = (np.stack([r, g, b], -1) * 255).astype("uint8")
        rgb[np.isnan(p)] = 200
        tiles.append(np.pad(rgb, ((0, 0), (0, 10), (0, 0)), constant_values=255))
    Image.fromarray(np.hstack(tiles)).save(path)


def main():
    A_all, ref = read_masked(LEVY)
    with rasterio.open(LEVY) as src:
        seasons = list(src.descriptions)
        prof = src.profile.copy()
    mask = study_mask(ref)
    prof.update(count=1, dtype="uint8", nodata=0)
    with rasterio.open(os.path.join(OUT, "study_area_mask_500m.tif"), "w", **prof) as dst:
        dst.write(mask.astype("uint8")[None])
    A_all[:, ~mask] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                # all-NaN pixels
        A = np.nanmean(A_all[[seasons.index(s) for s in CHECK_SEASONS]], 0)
        early, late = np.nanmean(A_all[:5], 0), np.nanmean(A_all[-5:], 0)

    rows = []
    print(f"Levy area (mean of {', '.join(CHECK_SEASONS)}) for pure pixels (WorldCover >= {PURE:.0%}, DW >= {PURE_DW:.0%}):")
    st, _ = read_masked(os.path.join(DL, "static", "static_500m.tif"))
    with rasterio.open(os.path.join(DL, "static", "static_500m.tif")) as src:
        wc_idx = [i for i, d in enumerate(src.descriptions) if d.startswith("wc2021_")]
        wc_names = [src.descriptions[i][7:-5] for i in wc_idx]
    class_stats(A, st[wc_idx], wc_names, "WorldCover 2021", rows, PURE)
    dw, dw_names = dw_500m(2021)
    class_stats(A, dw, dw_names, "DynamicWorld 2021", rows, PURE_DW)
    with open(os.path.join(OUT, "check_levy_by_class.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["product", "class", "n_pixels", "median_A", "q25", "q75"]] + rows)

    lim = np.nanpercentile(np.abs(np.concatenate([early[mask], late[mask]])), 98)
    diverging_png([early, late, late - early], os.path.join(OUT, "quicklook_levy_ds.png"), lim)
    print(f"saved check_levy_by_class.csv, quicklook_levy_ds.png (colour limit +/-{lim:.3f}), "
          f"study_area_mask_500m.tif ({mask.sum()} pixels)")


if __name__ == "__main__":
    main()
