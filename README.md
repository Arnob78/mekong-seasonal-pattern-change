# Code and change maps for the Vietnamese Mekong Delta, 2000-2024

Supporting material for the manuscript "Separating Overall Shifts from Changes in the Seasonal Pattern in the Vietnamese Mekong Delta with Path Signatures, 2000-2024" by Arnob Bormudoi and Masahiko Nagai (submitted to *Land*).

## Contents

- `Codes/`: Python scripts for the download and analysis, numbered in the order they are run. The script that only draws the figures of the paper is not included
- `maps/`: change maps (GeoTIFF, 500 m, WGS 84 / UTM zone 48N, EPSG:32648, 540 x 600 pixels)
- `tables/`: summary tables (CSV). The `sens_*` folders hold the sensitivity runs
- `environment.yml`: conda environment

## Periods

P1 = 2000-07, P2 = 2008-15, P3 = 2016-24. Years are the starting years of the November-June seasons.

## Maps

`mmd_<comparison>.tif` has 12 bands (nodata -9999): the p-value (`p_`), the squared MMD (`mmd2_`) and the significance flag (`sig_`, 1 = significant after Benjamini-Hochberg control at q = 0.05) for four feature sets: `W`, `V`, `joint` and `shape`.

`direction_P1vP3.tif`: 0 = no pattern change, 1 = cycle weaker and less green, 2 = cycle weaker and greener, 3 = cycle stronger, 254 = not tested, 255 = nodata.

## Terms

The files use some earlier names for the terms of the paper.

| Files | Paper |
|---|---|
| W, water path | water set (LSWI) |
| V, vegetation path | vegetation set (EVI) |
| joint | full test |
| shape | pattern test |
| level only | shift only |
| structural | pattern change |
| Levy area, A_WV | lead-lag area A(W,V) |

## Input data

The input data are not included because they are public in the Google Earth Engine data catalog:

- MODIS/061/MOD09A1, MODIS/061/MYD09A1, MODIS/061/MCD12Q1
- ESA/WorldCover/v200
- GOOGLE/DYNAMICWORLD/V1
- JRC/GSW1_4/YearlyHistory
- FAO/GAUL/2015/level1 and level2

The download script can also fetch other datasets that the paper does not use.

## How to run

An Earth Engine account and cloud project are needed. Run from the top folder:

```
conda env create -f environment.yml
conda activate 21_Land_new_paper
python Codes/01_GEE_Download.py --project <your-project> --groups aoi modis mcd12 static dw jrc
python Codes/02_Levy_Area_MODIS.py
python Codes/02b_Check_Levy.py
python Codes/03_MMD_Change.py
python Codes/03_MMD_Change.py --storey
python Codes/04_Class_Profiles.py
python Codes/05_Validate_JRC_DW.py
python Codes/06_Baseline_Comparison.py
python Codes/07_MCD12_Provinces.py
```

Sensitivity runs use the options `--tag`, `--min-cover`, `--bw-scale`, `--p1` and `--p3` of `03_MMD_Change.py`.
