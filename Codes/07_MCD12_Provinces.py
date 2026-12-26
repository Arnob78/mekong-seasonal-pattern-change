"""
Codes/07_MCD12_Provinces.py
===========================
Two summaries of the P1 vs P3 change groups of 03_MMD_Change.py (same groups as 05_Validate_JRC_DW.py):

  A. MODIS MCD12Q1 (IGBP, 500 m, same grid) land-cover families by group: mean share of pixels per
     family over 2001-03 and over 2022-24, and their change. A third independent product
     (MODIS land cover is not used by the tests).
  B. Area (km^2, 500 m pixel = 0.25 km^2) of each group per province (GAUL 2015 level 1).

Outputs (07_MCD12_Provinces/):
  mcd12_by_group.csv        group, family, share 2001-03, share 2022-24, change
  province_area_km2.csv     province, tested km2, km2 and share of tested per group
USAGE (21_Land_new_paper environment, from the project root):
    python Codes/07_MCD12_Provinces.py
"""

import csv
import importlib.util
import json
import os

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "07_MCD12_Provinces")
MCD = os.path.join(ROOT, "01_GEE_Download", "mcd12", "MCD12Q1_IGBP_2001_2025.tif")
PROV = os.path.join(ROOT, "01_GEE_Download", "aoi", "provinces_GAUL2015.geojson")
PIX_KM2 = 0.25

FAMILIES = {                                  # IGBP codes
    "tree cover": [1, 2, 3, 4, 5, 8, 9],          # forests + IGBP savannas (10-60% trees): orchards etc. here
    "shrub and grass": [6, 7, 10],
    "permanent wetland": [11],
    "cropland": [12],
    "cropland/natural mosaic": [14],
    "urban": [13],
    "water": [17],
    "other": [15, 16],
}
EARLY, LATE = (2001, 2002, 2003), (2022, 2023, 2024)


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "Codes", file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


va = load("val", "05_Validate_JRC_DW.py")
mc = va.mc if hasattr(va, "mc") else load("mmd", "03_MMD_Change.py")
GROUPS = va.GROUPS


def main():
    os.makedirs(OUT, exist_ok=True)
    with rasterio.open(mc.MASK) as src:
        mask = src.read(1).astype(bool)
        tr, crs, shape = src.transform, src.crs, src.shape
    g = va.groups(mask)

    # ---- A. MCD12Q1 families by group
    with rasterio.open(MCD) as src:
        assert src.shape == shape and src.transform == tr
        desc = list(src.descriptions)
        lc = {y: src.read(desc.index(f"IGBP_{y}") + 1) for y in EARLY + LATE}
    rows = []
    for k, gname in enumerate(GROUPS):
        sel = g == k
        for fam, codes in FAMILIES.items():
            e = np.mean([np.isin(lc[y][sel], codes).mean() for y in EARLY])
            l = np.mean([np.isin(lc[y][sel], codes).mean() for y in LATE])
            rows.append([gname, int(sel.sum()), fam, round(float(e), 4), round(float(l), 4), round(float(l - e), 4)])
    with open(os.path.join(OUT, "mcd12_by_group.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["group", "n_pixels", "family", "share_2001_03", "share_2022_24", "change"]] + rows)
    print("MCD12Q1 family shares 2001-03 -> 2022-24 (families with share >= 0.03):")
    for r in rows:
        if max(r[3], r[4]) >= 0.03:
            print(f"  {r[0]:26s} {r[2]:24s} {r[3]:.3f} -> {r[4]:.3f} ({r[5]:+.3f})")

    # ---- B. province areas
    gj = json.load(open(PROV, encoding="utf-8"))
    src_crs = gj.get("crs", {}).get("properties", {}).get("name", "EPSG:4326")
    if "CRS84" in src_crs:
        src_crs = "EPSG:4326"
    shapes, names = [], []
    for i, ft in enumerate(gj["features"], start=1):
        shapes.append((transform_geom(src_crs, crs.to_string(), ft["geometry"]), i))
        names.append(ft["properties"]["ADM1_NAME"])
    pid = rasterize(shapes, out_shape=shape, transform=tr, fill=0, dtype="int16")
    prow = []
    for i, nm in enumerate(names, start=1):
        inp = pid == i
        t = inp & (g >= 0)
        r = [nm, round(inp.sum() * PIX_KM2, 1), round(t.sum() * PIX_KM2, 1)]
        for k in range(len(GROUPS)):
            n = (t & (g == k)).sum()
            r += [round(n * PIX_KM2, 1), round(float(n / t.sum()) if t.sum() else 0.0, 4)]
        prow.append(r)
    t = (pid > 0) & (g >= 0)
    tot = ["All provinces", round((pid > 0).sum() * PIX_KM2, 1), round(t.sum() * PIX_KM2, 1)]
    for k in range(len(GROUPS)):
        n = (t & (g == k)).sum()
        tot += [round(n * PIX_KM2, 1), round(float(n / t.sum()), 4)]
    prow.sort(key=lambda r: r[0])
    prow.append(tot)
    hdr = ["province", "grid_km2", "tested_km2"]
    for x in GROUPS:
        x = x.replace(", ", "_").replace(" ", "_")
        hdr += [f"{x}_km2", f"{x}_share"]
    with open(os.path.join(OUT, "province_area_km2.csv"), "w", newline="") as f:
        csv.writer(f).writerows([hdr] + prow)
    print(f"tested pixels outside all provinces: {((pid == 0) & (g >= 0)).sum()}")
    print("province: tested km2 | level only, weaker-less green, weaker-greener, stronger (km2, share)")
    for r in prow:
        print(f"  {r[0]:14s} {r[2]:8.1f} | " + ", ".join(f"{r[3 + 2 * k]:7.1f} ({r[4 + 2 * k]:.1%})" for k in range(1, 5)))
    print("saved outputs in", OUT)


if __name__ == "__main__":
    main()
