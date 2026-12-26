"""
Codes/01_GEE_Download.py
========================
Data acquisition for the Land paper:
  "Rice -> aquaculture / orchard conversion in the Vietnamese Mekong Delta"
  (hydro-phenological Levy area + kernel two-sample tests; GEE data only).

STUDY AREA
  The 13 pre-2025 Mekong Delta provinces (FAO GAUL 2015 level 1):
  An Giang, Bac Lieu, Ben Tre, Ca Mau, Can Tho, Dong Thap, Hau Giang, Kien Giang,
  Long An, Soc Trang, Tien Giang, Tra Vinh, Vinh Long.
  Offshore island districts (Phu Quoc, Kien Hai) lie outside the grid.
  NOTE: Vietnam merged provinces in July 2025; we keep the old 13 units so that the
  2000-2025 statistics refer to the same territory every year.

GRIDS  (WGS 84 / UTM zone 48N, EPSG:32648; both grids share the same upper-left corner,
        so 1 coarse pixel = exactly 5 x 5 fine pixels)
  g500   500 m   x 430 000-700 000, y 925 000-1 225 000   540 x 600 px   (MODIS, MCD12Q1)
  gfine  100 m   same extent                               2700 x 3000 px (Sentinel-1/2, DW,
                                                                            JRC, WorldCover, GHSL)
  Climate grids stay on their native lat/lon grids (CHIRPS 0.05 deg, ERA5-Land 0.1 deg).
  The data are NOT clipped to the provinces; mask them later with aoi/*.geojson.

GROUPS  (default: all;  pick with --groups)
  aoi        province + district polygons (GeoJSON)
  modis      MOD09A1 (Terra) + MYD09A1 (Aqua) 8-day surface reflectance, QA-masked, merged
             -> NDVI, EVI, LSWI per 8-day period (46 bands per year), 2000-2025, 500 m
             (long record for the Levy-area and MMD analyses)
  mcd12      MCD12Q1 IGBP land cover 2001-2025, 500 m (reference)
  s1         Sentinel-1 GRD IW, monthly mean VV and VH (linear mean -> dB) + scene count,
             2015-2025, 100 m  (cloud-free water / structure signal)
  s2         Sentinel-2 L1C TOA harmonized + Cloud Score+ (cs_cdf >= 0.6), monthly median
             NDVI and MNDWI + clear-observation count, 2016-2025, 100 m
             (TOA, not SR: the SR archive over the delta is sparse before 2019 - 40 scenes in
             2017 vs ~1100 L1C - and one consistent product is needed for change tests)
  dw         Dynamic World annual mean class probabilities, 2016-2025, 100 m
             (consensus / pseudo-label source)
  jrc        JRC Global Surface Water yearly history 2000-2021: fraction seasonal and
             permanent water, 100 m
  static     Copernicus DEM, JRC GSW occurrence/seasonality/max extent, ESA WorldCover 2021
             class fractions, GHSL built-up fraction 2000-2020; on BOTH grids (100 m, 500 m)
  climate    CHIRPS monthly precipitation, ERA5-Land monthly T2m / P / evaporation / soil
             water, 2000-2025

STORAGE / SCALING (integers keep the files small; NODATA = -32768 for int16, -9999 float)
  NDVI, EVI, LSWI, S2 NDVI/MNDWI : value x 10000 (int16)
  S1 VV, VH                      : dB x 100       (int16)
  Dynamic World probabilities    : percent 0-100  (int16)
  JRC yearly water fractions     : fraction x 1000 (int16)
  counts                         : plain counts   (int16)
  static, climate                : float32 in physical units
Band names are written into each GeoTIFF (band descriptions) and into metadata.json.

HOW THE DOWNLOAD WORKS
  * Small products (MODIS, MCD12Q1, climate) are requested directly.
  * Heavy products (Sentinel-1/2, Dynamic World, JRC, static) are first computed on Google's
    servers as Earth Engine ASSETS (batch export, no time limit) in
    projects/<project>/assets/mekong_land, then downloaded.
  * Any image larger than --max-mb is fetched in horizontal strips and re-assembled
    locally (rasterio) into ONE compressed GeoTIFF per file.

USAGE  (21_Land_new_paper environment, from the project root):
    1) check the catalog first (fast):
         python Codes/01_GEE_Download.py --project <your-project> --inspect
    2) download everything:
         python Codes/01_GEE_Download.py --project <your-project>
       or a subset, e.g.
         python Codes/01_GEE_Download.py --project <your-project> --groups aoi modis --start 2000 --end 2025
Resumable: finished files are skipped, finished assets are just downloaded.
Server-side exports can take several hours; it is safe to Ctrl+C and re-run later.

OUTPUT: 01_GEE_Download/
    aoi\\ modis\\ mcd12\\ s1\\ s2\\ dw\\ jrc\\ static\\ climate\\
    download_log.txt, metadata.json
"""

import argparse
import json
import os
import shutil
import sys
import time

import ee
import requests

# ----------------------------------------------------------------------------
# Study area and grids
# ----------------------------------------------------------------------------
PROVINCES = ["An Giang", "Bac Lieu", "Ben Tre", "Ca Mau", "Can Tho city", "Dong Thap",
             "Hau Giang", "Kien Giang", "Long An", "Soc Trang", "Tien Giang", "Tra Vinh",
             "Vinh Long"]
ISLAND_DISTRICTS = ["Phu Quoc", "Kien Hai"]

CRS = "EPSG:32648"                       # WGS 84 / UTM 48N
X0, X1 = 430000, 700000                  # m (west, east)
Y0, Y1 = 925000, 1225000                 # m (south, north)
BBOX_LL = [104.25, 8.25, 106.95, 11.25]  # lon/lat box covering the UTM grid (+ margin)

NODATA_I = -32768
NODATA_F = -9999.0

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_NAME = os.path.splitext(os.path.basename(os.path.abspath(__file__)))[0]
DEFAULT_OUT = os.path.join(PROJECT_DIR, SCRIPT_NAME)


def make_grid(res):
    return dict(res=res, x0=X0, y1=Y1, w=int((X1 - X0) / res), h=int((Y1 - Y0) / res), crs=CRS)


G500 = make_grid(500)
GFINE = None                              # set in main() from --fine-res (default 100 m)

# lat/lon climate grids, aligned with the native pixel edges of each product
G_CHIRPS = dict(res=0.05, x0=104.25, y1=11.25, w=54, h=60, crs="EPSG:4326")
G_ERA5 = dict(res=0.1, x0=104.25, y1=11.25, w=27, h=30, crs="EPSG:4326")

YEARS = {                                # default year span of each group
    "modis": (2000, 2025), "mcd12": (2001, 2025), "s1": (2015, 2025), "s2": (2016, 2025),
    "dw": (2016, 2025), "jrc": (2000, 2021), "climate": (2000, 2025),
}

WC_CLASSES = [(10, "tree"), (20, "shrub"), (30, "grass"), (40, "crop"), (50, "built"),
              (60, "bare"), (80, "water"), (90, "wetland"), (95, "mangrove")]
DW_BANDS = ["water", "trees", "grass", "flooded_vegetation", "crops", "shrub_and_scrub",
            "built", "bare"]
MODIS_DOYS = list(range(1, 366, 8))      # 46 composite start days


def transform(g, col0=0, row0=0):
    return [g["res"], 0, g["x0"] + col0 * g["res"], 0, -g["res"], g["y1"] - row0 * g["res"]]


# ----------------------------------------------------------------------------
# Logging and helpers
# ----------------------------------------------------------------------------
LOGFILE = None


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    if LOGFILE:
        with open(LOGFILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def done(path):
    return os.path.exists(path) and os.path.getsize(path) > 1000


def bbox_geom():
    return ee.Geometry.Rectangle(BBOX_LL, "EPSG:4326", False)


def empty_like(names):
    """Fully masked image with the given band names (used when a period has no data)."""
    return ee.Image.constant([0] * len(names)).rename(names).updateMask(ee.Image(0))


def to_i16(img, scale):
    return img.multiply(scale).round().unmask(NODATA_I).toInt16()


def to_f32(img):
    return img.toFloat().unmask(NODATA_F)


# ----------------------------------------------------------------------------
# Download (direct request, split into strips when large) + local assembly
# ----------------------------------------------------------------------------
MAX_MB = 30


def _fetch(img, g, col0, row0, w, h, path, retries=4):
    params = {"name": os.path.splitext(os.path.basename(path))[0], "crs": g["crs"],
              "crs_transform": transform(g, col0, row0), "dimensions": f"{w}x{h}",
              "format": "GEO_TIFF"}
    for attempt in range(1, retries + 1):
        try:
            url = img.getDownloadURL(params)
            r = requests.get(url, timeout=1800)
            if r.status_code == 200 and r.content[:2] in (b"II", b"MM"):
                with open(path, "wb") as f:
                    f.write(r.content)
                return True
            log(f"    attempt {attempt}: HTTP {r.status_code} {r.text[:300]}")
        except Exception as e:
            log(f"    attempt {attempt}: {type(e).__name__}: {str(e)[:300]}")
        time.sleep(10 * attempt)
    return False


def download(img, g, path, bytes_per_value):
    """Download ee.Image `img` on grid `g` into ONE compressed GeoTIFF with band names."""
    if done(path):
        log(f"  skip (exists): {os.path.basename(path)}")
        return True
    import rasterio
    from rasterio.windows import Window

    os.makedirs(os.path.dirname(path), exist_ok=True)
    names = img.bandNames().getInfo()
    nb = len(names)
    max_px = MAX_MB * 1e6 / (nb * bytes_per_value)
    rows = max(1, min(g["h"], int(max_px // g["w"])))
    strips = [(r0, min(rows, g["h"] - r0)) for r0 in range(0, g["h"], rows)]
    tmp = path + "_parts"
    os.makedirs(tmp, exist_ok=True)
    log(f"  downloading {os.path.basename(path)}: {nb} bands, {g['w']}x{g['h']} px, "
        f"{len(strips)} strip(s)")
    def get(r0, h):
        """Fetch rows r0..r0+h; if Earth Engine keeps refusing (e.g. HTTP 503 'memory
        capacity exceeded'), split the strip in two and try the halves."""
        p = os.path.join(tmp, f"rows{r0:05d}_{h:05d}.tif")
        if done(p) or _fetch(img, g, 0, r0, g["w"], h, p, retries=3):
            return [(r0, h, p)]
        if h < 32:
            return None
        h1 = h // 2
        log(f"    splitting rows {r0}-{r0 + h} into two halves and retrying")
        a = get(r0, h1)
        b = get(r0 + h1, h - h1) if a is not None else None
        return a + b if b is not None else None

    parts = []
    for r0, h in strips:
        got = get(r0, h)
        if got is None:
            log(f"  FAILED: {os.path.basename(path)} (rows {r0}-{r0 + h}); re-run to resume")
            return False
        parts += got

    with rasterio.open(parts[0][2]) as src:
        prof = src.profile.copy()
    prof.update(driver="GTiff", width=g["w"], height=g["h"], count=nb,
                transform=rasterio.Affine(*transform(g)), compress="deflate", tiled=True,
                blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
    prof["predictor"] = 2 if prof["dtype"].startswith("int") else 3
    prof["nodata"] = NODATA_I if prof["dtype"].startswith("int") else NODATA_F
    out_tmp = path + ".tmp"
    with rasterio.open(out_tmp, "w", **prof) as dst:
        for r0, h, p in parts:
            with rasterio.open(p) as src:
                dst.write(src.read(), window=Window(0, r0, g["w"], h))
        for i, n in enumerate(names, start=1):
            dst.set_band_description(i, n)
    os.replace(out_tmp, path)
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"  saved: {os.path.basename(path)} ({os.path.getsize(path) / 1e6:.1f} MB)")
    return True


# ----------------------------------------------------------------------------
# Server-side (batch) route for heavy products
# ----------------------------------------------------------------------------
PROJECT = None
ASSET_ROOT = None
PENDING = []            # (task_id, asset_id, local_path, grid, bytes_per_value)
_ACTIVE = None


def init_asset_root():
    global ASSET_ROOT
    ASSET_ROOT = f"projects/{PROJECT}/assets/mekong_land"
    try:
        ee.data.getAsset(ASSET_ROOT)
    except Exception:
        ee.data.createAsset({"type": "FOLDER"}, ASSET_ROOT)
        log(f"created asset folder {ASSET_ROOT}")


def active_tasks():
    global _ACTIVE
    if _ACTIVE is None:
        _ACTIVE = {}
        try:
            for t in ee.data.getTaskList():
                if t.get("state") in ("READY", "RUNNING"):
                    _ACTIVE[t.get("description")] = t.get("id")
        except Exception:
            pass
    return _ACTIVE


def task_state(tid):
    try:
        st = ee.data.getTaskStatus(tid)[0]
        return st.get("state"), st.get("error_message", "")
    except Exception as e:
        return "UNKNOWN", str(e)[:200]


def submit(img, g, path, bytes_per_value):
    """Export `img` as an asset on grid g; it is downloaded later by wait_and_fetch()."""
    if done(path):
        log(f"  skip (exists): {os.path.basename(path)}")
        return
    name = os.path.splitext(os.path.basename(path))[0]
    aid = f"{ASSET_ROOT}/{name}"
    try:
        ee.data.getAsset(aid)
        log(f"  asset ready: {name}")
        download(ee.Image(aid), g, path, bytes_per_value)
        return
    except ee.EEException:
        pass
    if name in active_tasks():
        PENDING.append((active_tasks()[name], aid, path, g, bytes_per_value))
        log(f"  export already running: {name}")
        return
    task = ee.batch.Export.image.toAsset(
        image=img, description=name, assetId=aid, crs=g["crs"], crsTransform=transform(g),
        dimensions=f"{g['w']}x{g['h']}", maxPixels=int(1e13))
    task.start()
    PENDING.append((task.id, aid, path, g, bytes_per_value))
    log(f"  export started: {name} (task {task.id})")


def wait_and_fetch(poll=120, max_hours=24):
    if not PENDING:
        return
    log(f"waiting for {len(PENDING)} server-side export(s) "
        f"(safe to Ctrl+C and re-run later; finished assets are then just downloaded)")
    t_end = time.time() + max_hours * 3600
    todo = list(PENDING)
    while todo and time.time() < t_end:
        still = []
        for tid, aid, path, g, bpv in todo:
            state, err = task_state(tid)
            if state == "COMPLETED":
                download(ee.Image(aid), g, path, bpv)
            elif state in ("FAILED", "CANCELLED", "CANCEL_REQUESTED"):
                log(f"  EXPORT {state}: {os.path.basename(path)} {err}")
            else:
                still.append((tid, aid, path, g, bpv))
        todo = still
        if todo:
            log(f"  {len(todo)} export(s) still running ...")
            time.sleep(poll)
    if todo:
        log(f"  stopped waiting; {len(todo)} export(s) unfinished - re-run the script later")


# ----------------------------------------------------------------------------
# AOI
# ----------------------------------------------------------------------------
def provinces_fc():
    return ee.FeatureCollection("FAO/GAUL/2015/level1").filter(
        ee.Filter.inList("ADM1_NAME", PROVINCES))


def districts_fc():
    return (ee.FeatureCollection("FAO/GAUL/2015/level2")
            .filter(ee.Filter.inList("ADM1_NAME", PROVINCES))
            .filter(ee.Filter.inList("ADM2_NAME", ISLAND_DISTRICTS).Not()))


def group_aoi(out):
    folder = os.path.join(out, "aoi")
    os.makedirs(folder, exist_ok=True)
    keep1 = ["ADM0_NAME", "ADM1_CODE", "ADM1_NAME"]
    keep2 = keep1 + ["ADM2_CODE", "ADM2_NAME"]
    for name, fc, keep in (("provinces_GAUL2015", provinces_fc(), keep1),
                           ("districts_GAUL2015", districts_fc(), keep2)):
        path = os.path.join(folder, name + ".geojson")
        if done(path):
            log(f"  skip (exists): {name}.geojson")
            continue
        fc2 = fc.map(lambda f: ee.Feature(f.geometry().simplify(50), f.toDictionary(keep)))
        gj = fc2.getInfo()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(gj, f)
        log(f"  saved: {name}.geojson ({len(gj['features'])} features)")


# ----------------------------------------------------------------------------
# MODIS 8-day reflectance -> NDVI / EVI / LSWI  (Terra + Aqua merged)
# ----------------------------------------------------------------------------
def modis_prep(im):
    qa = im.select("StateQA")
    clear = (qa.bitwiseAnd(3).eq(0)                              # bits 0-1 cloud state: clear
             .And(qa.rightShift(2).bitwiseAnd(1).eq(0))          # bit 2 cloud shadow
             .And(qa.rightShift(6).bitwiseAnd(3).neq(3))         # bits 6-7 aerosol: not high
             .And(qa.rightShift(8).bitwiseAnd(3).lte(1))         # bits 8-9 cirrus: none/small
             .And(qa.rightShift(10).bitwiseAnd(1).eq(0))         # bit 10 internal cloud flag
             .And(qa.rightShift(13).bitwiseAnd(1).eq(0)))        # bit 13 adjacent to cloud
    # land/water flag (bits 3-5) is deliberately NOT used: ponds and flooded paddies are water
    sr = im.select(["sur_refl_b01", "sur_refl_b02", "sur_refl_b03", "sur_refl_b06"])
    # red, NIR and SWIR must be > 0 (near-zero / negative values over water make the
    # normalised differences explode); blue may be slightly negative after atmospheric
    # correction and is only used in EVI
    valid = (sr.select(["sur_refl_b01", "sur_refl_b02", "sur_refl_b06"])
             .reduce(ee.Reducer.min()).gt(0)
             .And(sr.select("sur_refl_b03").gt(-100))
             .And(sr.reduce(ee.Reducer.max()).lt(16000)))
    sr = sr.multiply(0.0001).updateMask(clear.And(valid))
    red, nir, blue, swir = (sr.select(b) for b in
                            ("sur_refl_b01", "sur_refl_b02", "sur_refl_b03", "sur_refl_b06"))
    ndvi = nir.subtract(red).divide(nir.add(red)).clamp(-1, 1).rename("NDVI")
    evi = (nir.subtract(red).multiply(2.5)
           .divide(nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1))
           .clamp(-1, 1).rename("EVI"))
    lswi = nir.subtract(swir).divide(nir.add(swir)).clamp(-1, 1).rename("LSWI")
    return ndvi.addBands(evi).addBands(lswi)


def modis_year(year):
    col = (ee.ImageCollection("MODIS/061/MOD09A1")
           .merge(ee.ImageCollection("MODIS/061/MYD09A1"))
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
           .filterBounds(bbox_geom()))
    out = {}
    for idx in ("NDVI", "EVI", "LSWI"):
        bands = []
        for d in MODIS_DOYS:
            sub = col.filter(ee.Filter.calendarRange(d, d, "day_of_year"))
            name = f"{idx}_{d:03d}"
            comp = ee.Image(ee.Algorithms.If(
                sub.size().gt(0),
                sub.map(modis_prep).select(idx).mean().rename(name),
                empty_like([name])))
            bands.append(comp)
        out[idx] = to_i16(ee.Image.cat(bands), 10000)
    return out


def group_modis(out, y0, y1):
    for y in range(y0, y1 + 1):
        imgs = modis_year(y)
        for idx, img in imgs.items():
            download(img, G500, os.path.join(out, "modis", f"MODIS_{idx}_8day_{y}.tif"), 2)


def group_mcd12(out, y0, y1):
    col = ee.ImageCollection("MODIS/061/MCD12Q1").select("LC_Type1")
    last = ee.Date(col.aggregate_max("system:time_start")).get("year").getInfo()
    y1 = min(y1, last)
    bands = [col.filterDate(f"{y}-01-01", f"{y + 1}-01-01").first().rename(f"IGBP_{y}")
             for y in range(y0, y1 + 1)]
    img = ee.Image.cat(bands).unmask(NODATA_I).toInt16()
    download(img, G500, os.path.join(out, "mcd12", f"MCD12Q1_IGBP_{y0}_{y1}.tif"), 2)


# ----------------------------------------------------------------------------
# Sentinel-1 monthly VV / VH
# ----------------------------------------------------------------------------
def s1_year(year, months=range(1, 13)):
    col = (ee.ImageCollection("COPERNICUS/S1_GRD")
           .filterBounds(bbox_geom())
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
           .filter(ee.Filter.eq("resolution_meters", 10)))

    def lin(im):
        ang = im.select("angle")
        ok = im.select("VV").gt(-30).And(ang.gt(30.5)).And(ang.lt(45.5))   # border noise
        return (ee.Image(10).pow(im.select(["VV", "VH"]).divide(10))
                .updateMask(ok).copyProperties(im, ["system:time_start"]))

    col = col.map(lin)
    bands = []
    for m in months:
        sub = col.filter(ee.Filter.calendarRange(m, m, "month"))
        names = [f"VV_{m:02d}", f"VH_{m:02d}", f"N_{m:02d}"]
        comp = sub.mean().addBands(sub.select("VV").count().rename("cnt"))
        comp = (comp.setDefaultProjection(CRS, None, 10)
                .reduceResolution(ee.Reducer.mean(), maxPixels=1024))
        db = comp.select([0, 1]).log10().multiply(1000)              # dB x 100
        cnt = comp.select([2])
        img = db.addBands(cnt).rename(names).round().unmask(NODATA_I).toInt16()
        bands.append(ee.Image(ee.Algorithms.If(sub.size().gt(0), img,
                                               empty_like(names).unmask(NODATA_I).toInt16())))
    return ee.Image.cat(bands)


QUARTERS = [range(1, 4), range(4, 7), range(7, 10), range(10, 13)]


def s1_parts(out, y):
    return [os.path.join(out, "s1", "parts", f"S1_monthly_{y}_q{k}.tif") for k in range(1, 5)]


def group_s1(out, y0, y1):
    """Whole-year export as before; a year whose whole-year export failed ("User memory
    limit exceeded" in busy years) is re-exported as 4 quarterly pieces, joined by s1_merge()."""
    for y in range(y0, y1 + 1):
        full = os.path.join(out, "s1", f"S1_monthly_{y}.tif")
        name = f"S1_monthly_{y}"
        try:
            ee.data.getAsset(f"{ASSET_ROOT}/{name}")
            full_alive = True
        except ee.EEException:
            full_alive = name in active_tasks()
        if done(full) or full_alive:
            submit(s1_year(y), GFINE, full, 2)
            continue
        for q, path in zip(QUARTERS, s1_parts(out, y)):
            submit(s1_year(y, q), GFINE, path, 2)


def s1_merge(out):
    """Join the 4 quarterly pieces into S1_monthly_<y>.tif (same 36 bands, same order)."""
    import numpy as np
    import rasterio
    for y in range(YEARS["s1"][0], YEARS["s1"][1] + 1):
        full, parts = os.path.join(out, "s1", f"S1_monthly_{y}.tif"), s1_parts(out, y)
        if done(full) or not all(done(p) for p in parts):
            continue
        data, names = [], []
        for p in parts:
            with rasterio.open(p) as src:
                data.append(src.read())
                names += list(src.descriptions)
                prof = src.profile.copy()
        a = np.concatenate(data)
        prof.update(count=a.shape[0])
        with rasterio.open(full + ".tmp", "w", **prof) as dst:
            dst.write(a)
            for i, n in enumerate(names, start=1):
                dst.set_band_description(i, n)
        os.replace(full + ".tmp", full)
        log(f"  saved: {os.path.basename(full)} (joined from 4 quarterly pieces)")


# ----------------------------------------------------------------------------
# Sentinel-2 monthly NDVI / MNDWI (Cloud Score+ masked)
# ----------------------------------------------------------------------------
def s2_year(year):
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    col = (ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
           .filterBounds(bbox_geom())
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 90))
           .linkCollection(cs, ["cs_cdf"]))

    def prep(im):
        ok = im.select("cs_cdf").gte(0.6)
        nd = im.normalizedDifference(["B8", "B4"]).rename("NDVI")
        mn = im.normalizedDifference(["B3", "B11"]).rename("MNDWI")
        return nd.addBands(mn).updateMask(ok).copyProperties(im, ["system:time_start"])

    col = col.map(prep)
    bands = []
    for m in range(1, 13):
        sub = col.filter(ee.Filter.calendarRange(m, m, "month"))
        names = [f"NDVI_{m:02d}", f"MNDWI_{m:02d}", f"N_{m:02d}"]
        comp = sub.median().addBands(sub.select("NDVI").count().rename("cnt"))
        comp = (comp.setDefaultProjection(CRS, None, 10)
                .reduceResolution(ee.Reducer.mean(), maxPixels=1024))
        img = (comp.select([0, 1]).multiply(10000).addBands(comp.select([2]))
               .rename(names).round().unmask(NODATA_I).toInt16())
        bands.append(ee.Image(ee.Algorithms.If(sub.size().gt(0), img,
                                               empty_like(names).unmask(NODATA_I).toInt16())))
    return ee.Image.cat(bands)


def group_s2(out, y0, y1):
    for y in range(y0, y1 + 1):
        submit(s2_year(y), GFINE, os.path.join(out, "s2", f"S2_monthly_{y}.tif"), 2)


# ----------------------------------------------------------------------------
# Dynamic World annual mean probabilities
# ----------------------------------------------------------------------------
def dw_year(year):
    col = (ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(bbox_geom())
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01"))
    comp = col.select(DW_BANDS).mean().multiply(100).addBands(
        col.select("water").count().rename("cnt"))
    comp = (comp.setDefaultProjection(CRS, None, 10)
            .reduceResolution(ee.Reducer.mean(), maxPixels=1024))
    names = [f"p_{b}" for b in DW_BANDS] + ["n_obs"]
    return comp.rename(names).round().unmask(NODATA_I).toInt16()


def group_dw(out, y0, y1):
    for y in range(y0, y1 + 1):
        submit(dw_year(y), GFINE, os.path.join(out, "dw", f"DW_annual_{y}.tif"), 2)


# ----------------------------------------------------------------------------
# JRC yearly water history
# ----------------------------------------------------------------------------
def group_jrc(out, y0, y1):
    col = ee.ImageCollection("JRC/GSW1_4/YearlyHistory")
    bands = []
    for y in range(y0, y1 + 1):
        wc = col.filterDate(f"{y}-01-01", f"{y + 1}-01-01").first().select("waterClass")
        wc = wc.updateMask(wc.gt(0))                          # 0 = no observation
        bands += [wc.eq(2).rename(f"seasonal_{y}"), wc.eq(3).rename(f"permanent_{y}")]
    img = ee.Image.cat(bands).setDefaultProjection("EPSG:4326", None, 30)
    img = img.reduceResolution(ee.Reducer.mean(), maxPixels=1024)
    submit(to_i16(img, 1000), GFINE, os.path.join(out, "jrc", f"JRC_yearly_water_{y0}_{y1}.tif"), 2)


# ----------------------------------------------------------------------------
# Static layers (both grids)
# ----------------------------------------------------------------------------
def static_image():
    def agg(img, src_scale, crs="EPSG:4326"):
        return (img.setDefaultProjection(crs, None, src_scale)
                .reduceResolution(ee.Reducer.mean(), maxPixels=65535))

    dem = (ee.ImageCollection("COPERNICUS/DEM/GLO30").filterBounds(bbox_geom())
           .select("DEM").mosaic().rename("elev_m"))
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    water = (gsw.select("occurrence").unmask(0).rename("gsw_occurrence_pct")
             .addBands(gsw.select("seasonality").unmask(0).rename("gsw_seasonality_months"))
             .addBands(gsw.select("max_extent").unmask(0).rename("gsw_max_extent_frac")))
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    wcf = ee.Image.cat([wc.eq(v).rename(f"wc2021_{n}_frac") for v, n in WC_CLASSES])
    ghsl = ee.ImageCollection("JRC/GHSL/P2023A/GHS_BUILT_S")
    built = ee.Image.cat([
        ee.Image(f"JRC/GHSL/P2023A/GHS_BUILT_S/{y}").select("built_surface")
        .divide(10000).rename(f"built_frac_{y}") for y in (2000, 2005, 2010, 2015, 2020)])
    ghsl_proj = ghsl.first().projection()
    built = built.setDefaultProjection(ghsl_proj).reduceResolution(ee.Reducer.mean(),
                                                                   maxPixels=1024)
    return ee.Image.cat([agg(dem, 30), agg(water, 30), agg(wcf, 10), built])


def group_static(out):
    img = to_f32(static_image())
    res = GFINE["res"]
    submit(img, GFINE, os.path.join(out, "static", f"static_{res}m.tif"), 4)
    # static_500m is NOT exported: averaging 10 m WorldCover straight to 500 m fails in
    # Earth Engine ("Reprojection output too large"). It is block-averaged locally from the
    # fine file instead (exact, because the 500 m grid is k x k fine pixels): static_500m().


def static_500m(out):
    """Average static_<fine>m.tif over k x k blocks -> static_500m.tif (nodata-aware)."""
    import rasterio
    res = GFINE["res"]
    src_path = os.path.join(out, "static", f"static_{res}m.tif")
    dst_path = os.path.join(out, "static", "static_500m.tif")
    if done(dst_path) or not done(src_path):
        return
    k = 500 // res
    with rasterio.open(src_path) as src:
        a = src.read(masked=True).astype("float64")
        names, prof = src.descriptions, src.profile.copy()
    nb, h, w = a.shape
    m = a.reshape(nb, h // k, k, w // k, k).mean(axis=(2, 4))   # masked mean ignores nodata
    prof.update(width=w // k, height=h // k, transform=rasterio.Affine(*transform(G500)))
    with rasterio.open(dst_path, "w", **prof) as dst:
        dst.write(m.filled(NODATA_F).astype("float32"))
        for i, n in enumerate(names, start=1):
            dst.set_band_description(i, n)
    log(f"  saved: static_500m.tif (block mean of {k}x{k} {res} m pixels)")


# ----------------------------------------------------------------------------
# Climate (native grids)
# ----------------------------------------------------------------------------
def group_climate(out, y0, y1):
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
    era = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
    for y in range(y0, y1 + 1):
        cb, eb = [], []
        for m in range(1, 13):
            s = ee.Date.fromYMD(y, m, 1)
            e = s.advance(1, "month")
            sub = chirps.filterDate(s, e)
            cb.append(ee.Image(ee.Algorithms.If(sub.size().gt(0),
                                                sub.sum().rename(f"P_{m:02d}"),
                                                empty_like([f"P_{m:02d}"]))))
            im = era.filterDate(s, e)
            names = [f"T2m_C_{m:02d}", f"P_mm_{m:02d}", f"E_mm_{m:02d}", f"SWC1_{m:02d}"]
            ei = ee.Image(ee.Algorithms.If(
                im.size().gt(0),
                ee.Image(im.first()).select(["temperature_2m", "total_precipitation_sum",
                                             "total_evaporation_sum",
                                             "volumetric_soil_water_layer_1"])
                .multiply(ee.Image.constant([1, 1000, 1000, 1]))
                .subtract(ee.Image.constant([273.15, 0, 0, 0])).rename(names),
                empty_like(names)))
            eb.append(ei)
        download(to_f32(ee.Image.cat(cb)), G_CHIRPS,
                 os.path.join(out, "climate", f"CHIRPS_monthly_mm_{y}.tif"), 4)
        download(to_f32(ee.Image.cat(eb)), G_ERA5,
                 os.path.join(out, "climate", f"ERA5L_monthly_{y}.tif"), 4)


# ----------------------------------------------------------------------------
# Inspect
# ----------------------------------------------------------------------------
def inspect():
    bb = bbox_geom()
    print("=" * 78)
    print("GEE CATALOG INSPECTION - Mekong Delta")
    print("=" * 78)
    pv = provinces_fc()
    print(f"provinces found: {pv.size().getInfo()} / {len(PROVINCES)}")
    print(f"districts (mainland): {districts_fc().size().getInfo()}")
    print(f"grid 500 m: {G500['w']} x {G500['h']} px;  fine grid {GFINE['res']} m: "
          f"{GFINE['w']} x {GFINE['h']} px  ({CRS})")
    checks = [
        ("MODIS Terra MOD09A1", "MODIS/061/MOD09A1", [2000, 2001, 2013, 2025]),
        ("MODIS Aqua  MYD09A1", "MODIS/061/MYD09A1", [2002, 2003, 2025]),
        ("Sentinel-1 GRD", "COPERNICUS/S1_GRD", list(range(2014, 2027))),
        ("Sentinel-2 SR harm.", "COPERNICUS/S2_SR_HARMONIZED", [2017, 2018, 2025]),
        ("Sentinel-2 L1C harm.", "COPERNICUS/S2_HARMONIZED", [2016, 2017, 2018, 2025]),
        ("Cloud Score+ S2", "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED", [2017, 2025]),
        ("Dynamic World", "GOOGLE/DYNAMICWORLD/V1", [2015, 2016, 2025]),
        ("MCD12Q1", "MODIS/061/MCD12Q1", [2001, 2023, 2024, 2025]),
        ("JRC yearly", "JRC/GSW1_4/YearlyHistory", [2000, 2021, 2022]),
        ("CHIRPS daily", "UCSB-CHG/CHIRPS/DAILY", [2000, 2025, 2026]),
        ("ERA5-Land monthly", "ECMWF/ERA5_LAND/MONTHLY_AGGR", [2000, 2025, 2026]),
    ]
    for label, cid, years in checks:
        print(f"\n[{label}] {cid}")
        try:
            col = ee.ImageCollection(cid).filterBounds(bb)
            print(f"   bands: {col.first().bandNames().getInfo()}")
            counts = {y: col.filterDate(f"{y}-01-01", f"{y + 1}-01-01").size() for y in years}
            counts = ee.Dictionary({str(k): v for k, v in counts.items()}).getInfo()
            print("   images per year: " + ", ".join(f"{k}:{v}" for k, v in counts.items()))
        except Exception as e:
            print(f"   ERROR: {str(e)[:200]}")
    for label, cid in [("JRC GSW", "JRC/GSW1_4/GlobalSurfaceWater")]:
        print(f"\n[{label}] {cid}: {ee.Image(cid).bandNames().getInfo()}")
    for label, cid in [("ESA WorldCover v200", "ESA/WorldCover/v200"),
                       ("GHSL built S", "JRC/GHSL/P2023A/GHS_BUILT_S"),
                       ("Copernicus DEM", "COPERNICUS/DEM/GLO30")]:
        col = ee.ImageCollection(cid)
        idx = col.aggregate_array("system:index").getInfo()
        print(f"\n[{label}] {cid}: {len(idx)} images; first ids {idx[:8]}")
    print("\nDone. Please paste this whole output back.")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--project", required=True, help="your Google Earth Engine cloud project")
    ap.add_argument("--groups", nargs="+",
                    default=["aoi", "modis", "mcd12", "climate", "static", "s1", "s2", "dw",
                             "jrc"])
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--end", type=int, default=2025)
    ap.add_argument("--fine-res", type=int, default=100,
                    help="resolution (m) of the Sentinel / DW / JRC grid; must divide 500")
    ap.add_argument("--max-mb", type=float, default=30,
                    help="max size of one download request before splitting into strips")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--no-wait", action="store_true",
                    help="start the server-side exports and exit (re-run later to download)")
    a = ap.parse_args()

    global PROJECT, GFINE, LOGFILE, MAX_MB
    if 500 % a.fine_res:
        sys.exit("--fine-res must divide 500 (e.g. 50, 100, 250)")
    PROJECT, MAX_MB = a.project, a.max_mb
    GFINE = make_grid(a.fine_res)
    ee.Initialize(project=a.project)
    print(f"Earth Engine initialized with project: {a.project}")

    if a.inspect:
        inspect()
        return

    os.makedirs(a.out, exist_ok=True)
    LOGFILE = os.path.join(a.out, "download_log.txt")
    log(f"=== download start; groups={a.groups} years={a.start}-{a.end} "
        f"fine={a.fine_res} m ===")
    init_asset_root()

    def span(g):
        lo, hi = YEARS[g]
        return max(lo, a.start), min(hi, a.end)

    for g in a.groups:
        log(f"[{g}]")
        try:
            if g == "aoi":
                group_aoi(a.out)
            elif g == "static":
                group_static(a.out)
            elif g in YEARS:
                y0, y1 = span(g)
                if y0 > y1:
                    log(f"  no years in range for {g}")
                    continue
                globals()[f"group_{g}"](a.out, y0, y1)
            else:
                log(f"  unknown group {g}")
        except Exception as e:
            log(f"  ERROR in group {g}: {type(e).__name__}: {str(e)[:400]}")

    meta = {
        "study_area": {"provinces_GAUL2015": PROVINCES, "excluded_island_districts":
                       ISLAND_DISTRICTS},
        "grids": {"g500": G500, "gfine": GFINE, "chirps": G_CHIRPS, "era5": G_ERA5},
        "nodata": {"int16": NODATA_I, "float32": NODATA_F},
        "scaling": {"MODIS NDVI/EVI/LSWI": "x10000", "S1 VV/VH": "dB x100",
                    "S2 NDVI/MNDWI": "x10000", "DW p_*": "percent", "JRC": "fraction x1000",
                    "static/climate": "physical units (float32)"},
        "modis_composite_doys": MODIS_DOYS,
        "datasets": {
            "modis": ["MODIS/061/MOD09A1", "MODIS/061/MYD09A1"],
            "mcd12": "MODIS/061/MCD12Q1", "s1": "COPERNICUS/S1_GRD",
            "s2": ["COPERNICUS/S2_HARMONIZED (L1C TOA)", "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"],
            "dw": "GOOGLE/DYNAMICWORLD/V1", "jrc": "JRC/GSW1_4/YearlyHistory",
            "static": ["COPERNICUS/DEM/GLO30", "JRC/GSW1_4/GlobalSurfaceWater",
                       "ESA/WorldCover/v200", "JRC/GHSL/P2023A/GHS_BUILT_S"],
            "climate": ["UCSB-CHG/CHIRPS/DAILY", "ECMWF/ERA5_LAND/MONTHLY_AGGR"],
            "aoi": ["FAO/GAUL/2015/level1", "FAO/GAUL/2015/level2"]},
    }
    with open(os.path.join(a.out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if a.no_wait:
        log(f"{len(PENDING)} export(s) running on the server; re-run later to download them")
    else:
        wait_and_fetch()
    if "static" in a.groups:
        static_500m(a.out)
    if "s1" in a.groups:
        s1_merge(a.out)
    log("=== done ===")


if __name__ == "__main__":
    sys.exit(main())
