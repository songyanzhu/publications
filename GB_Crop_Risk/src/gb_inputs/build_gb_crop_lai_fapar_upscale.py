"""Apply 2024 S2 crop/pixel ratios to weekly MODIS LAI/FAPAR and upscale over GB.

All processing is local. MODIS input tiles are weekly 463.3127 m GeoTIFFs
downloaded previously; UKCEH 2024 polygons supply crop-area fractions. S2
seasonal crop-to-whole-pixel ratios are transferred to unsampled pixels from
the nearest 2,400-pixel calibration sample of the same crop class.

Outputs are resumable, tile/year Parquet files. Run:
  python src/build_gb_crop_lai_fapar_upscale.py
"""
from __future__ import annotations
import os

import argparse
import json
import math
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.warp import transform_bounds
from scipy.spatial import cKDTree


ROOT = Path(os.environ.get("CROP_RISK_ROOT", Path(__file__).resolve().parents[2]))
MODIS_ROOT = ROOT / "data/raw/weekly_satellite/MODIS"
SAMPLE_CSV = ROOT / "outputs/gb_crop_lai_decomposition/gb_2400_modis_pixel_stratified_sample.csv"
S2_BATCH_DIR = ROOT / "outputs/gb_crop_lai_decomposition/s2_seasonal_2400_2024/batches_p020"
UKCEH_GPKG = ROOT / "data/raw/ukceh_crops_2016_2024/lccm-2024_6501934/lccm-2024_6501934.gpkg"
OUT = ROOT / "outputs/gb_crop_lai_decomposition/modis_crop_upscale_2016_2024"
S2_CLASSES = [
    "Grass", "Winter wheat", "Spring barley", "Other crops", "Winter barley",
    "Oilseed rape", "Potatoes", "Spring oats", "Spring wheat", "Maize",
    "Spring field beans", "Beet (sugar beet / fodder beet)", "Peas",
    "Winter field beans", "Winter oats",
]
SEASONS = ("winter", "spring", "summer", "autumn")
SEASON_INDEX = {s: i for i, s in enumerate(SEASONS)}
SUBPIXELS = 10  # 1% area-fraction increments on a 46.3 m subgrid
RES = 463.3127165
X0 = -20015109.354
Y0 = 10007554.677003
MODIS_CRS = "+proj=sinu +R=6371007.181 +nadgrids=@null +wktext +units=m +no_defs"
PIXEL_AREA_M2 = RES * RES

UPSCALE_SCHEMA = pa.schema([
    ("date", pa.date32()), ("year", pa.int16()), ("week", pa.int8()),
    ("row", pa.int32()), ("col", pa.int32()),
    ("longitude", pa.float32()), ("latitude", pa.float32()),
    ("crop_class", pa.string()), ("crop_area_fraction", pa.float32()),
    ("MODIS_LAI_m2_m2", pa.float32()), ("MODIS_FAPAR", pa.float32()),
    ("MODIS_EVI2", pa.float32()), ("MODIS_valid_reflectance_obs", pa.float32()),
    ("S2_to_pixel_LAI_ratio", pa.float32()), ("S2_to_pixel_FAPAR_ratio", pa.float32()),
    ("calibration_distance_km", pa.float32()),
    ("crop_LAI_m2_m2", pa.float32()), ("crop_FAPAR", pa.float32()),
])
SAMPLE_SCHEMA = pa.schema([
    ("date", pa.date32()), ("year", pa.int16()), ("week", pa.int8()),
    ("sample_id", pa.string()), ("row", pa.int32()), ("col", pa.int32()),
    ("dominant_crop", pa.string()), ("region", pa.string()),
    ("crop_class", pa.string()), ("crop_area_fraction", pa.float32()),
    ("MODIS_LAI_m2_m2", pa.float32()), ("MODIS_FAPAR", pa.float32()),
    ("MODIS_EVI2", pa.float32()), ("MODIS_valid_reflectance_obs", pa.float32()),
    ("S2_to_pixel_LAI_ratio", pa.float32()), ("S2_to_pixel_FAPAR_ratio", pa.float32()),
    ("crop_LAI_m2_m2", pa.float32()), ("crop_FAPAR", pa.float32()),
])


def season_for(d: date) -> str:
    if d.month in (12, 1, 2):
        return "winter"
    if d.month in (3, 4, 5):
        return "spring"
    if d.month in (6, 7, 8):
        return "summer"
    return "autumn"


def tile_key(path: Path) -> tuple[float, float]:
    m = re.fullmatch(r"modis_(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)\.tif", path.name)
    if not m:
        raise ValueError(f"Unexpected MODIS tile name: {path.name}")
    return float(m.group(1)), float(m.group(2))


def tile_label(key: tuple[float, float]) -> str:
    def f(x: float) -> str:
        return str(int(x)) if x.is_integer() else str(x)
    return f"{f(key[0])}_{f(key[1])}"


def read_s2_and_calibrators(sample: pd.DataFrame):
    files = sorted(S2_BATCH_DIR.glob("batch_*_*.csv"))
    if len(files) != 480:
        raise RuntimeError(f"Expected 480 completed S2 batch CSVs, found {len(files)}")
    usecols = ["sample_id", "row", "col", "region_type", "crop_class", "area_fraction",
               "season", "S2_LAI_mean", "S2_LAI_valid_10m", "S2_FAPAR_mean",
               "S2_FAPAR_valid_10m"]
    s2 = pd.concat((pd.read_csv(f, usecols=usecols) for f in files), ignore_index=True)
    for c in ("S2_LAI_mean", "S2_FAPAR_mean", "S2_LAI_valid_10m", "S2_FAPAR_valid_10m", "area_fraction"):
        s2[c] = pd.to_numeric(s2[c], errors="coerce")
    whole = (s2.loc[s2.region_type.eq("pixel"),
                    ["sample_id", "season", "S2_LAI_mean", "S2_FAPAR_mean",
                     "S2_LAI_valid_10m", "S2_FAPAR_valid_10m"]]
             .drop_duplicates(["sample_id", "season"])
             .rename(columns={"S2_LAI_mean": "pixel_LAI", "S2_FAPAR_mean": "pixel_FAPAR",
                              "S2_LAI_valid_10m": "pixel_LAI_n", "S2_FAPAR_valid_10m": "pixel_FAPAR_n"}))
    crops = s2.loc[s2.region_type.eq("crop") & s2.crop_class.isin(S2_CLASSES)].copy()
    crops = crops.merge(whole, on=["sample_id", "season"], how="left", validate="many_to_one")
    crops["S2_to_pixel_LAI_ratio"] = np.where(
        (crops.S2_LAI_valid_10m > 0) & (crops.pixel_LAI_n > 0) & (crops.pixel_LAI > 0.02),
        crops.S2_LAI_mean / crops.pixel_LAI, np.nan)
    crops["S2_to_pixel_FAPAR_ratio"] = np.where(
        (crops.S2_FAPAR_valid_10m > 0) & (crops.pixel_FAPAR_n > 0) & (crops.pixel_FAPAR > 0.02),
        crops.S2_FAPAR_mean / crops.pixel_FAPAR, np.nan)
    crops = crops.replace([np.inf, -np.inf], np.nan)
    sample_xy = sample.set_index("sample_id")[["pixel_center_x_sinu_m", "pixel_center_y_sinu_m"]]
    crops = crops.join(sample_xy, on="sample_id")
    calibrators = {}
    for (crop, season), group in crops.groupby(["crop_class", "season"]):
        valid = group.dropna(subset=["S2_to_pixel_LAI_ratio", "S2_to_pixel_FAPAR_ratio"])
        # Keep separate nearest-neighbour source sets when either variable has gaps.
        item = {}
        for variable in ("LAI", "FAPAR"):
            col = f"S2_to_pixel_{variable}_ratio"
            v = group.dropna(subset=[col]).drop_duplicates("sample_id")
            if len(v):
                xy = v[["pixel_center_x_sinu_m", "pixel_center_y_sinu_m"]].to_numpy(float)
                item[variable] = (cKDTree(xy), v[col].to_numpy(np.float32), v.sample_id.to_numpy(str), xy)
        if item:
            calibrators[(crop, season)] = item
    return crops, calibrators


def sample_tile_keys(sample: pd.DataFrame) -> pd.Series:
    x = np.floor((sample.lon.to_numpy(float) + 10.0) / 2.5) * 2.5 - 10.0
    y = np.floor((sample.lat.to_numpy(float) - 45.0) / 2.5) * 2.5 + 45.0
    return pd.Series([tile_label((a, b)) for a, b in zip(x, y)], index=sample.index)


def tile_grid_coverage(base_files: list[Path]) -> dict[str, tuple[int, int, int, int]]:
    """Return each source tile's inclusive global MODIS row/column bounds."""
    coverage = {}
    for path in base_files:
        with rasterio.open(path) as ds:
            row0 = int(round((Y0 - ds.transform.f) / RES))
            col0 = int(round((ds.transform.c - X0) / RES))
            coverage[tile_label(tile_key(path))] = (
                row0, row0 + ds.height - 1, col0, col0 + ds.width - 1
            )
    return coverage


def crop_fraction_table(template: Path, key: tuple[float, float], cache_dir: Path,
                        coverage: dict[str, tuple[int, int, int, int]],
                        force: bool = False) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"crop_fractions_{tile_label(key)}.parquet"
    if cache.exists() and cache.stat().st_size > 100 and not force:
        cached = pd.read_parquet(cache)
        if "longitude" in cached.columns:
            return cached
    with rasterio.open(template) as ds:
        h, w, transform, crs = ds.height, ds.width, ds.transform, ds.crs
        bounds = transform_bounds(crs, "EPSG:27700", *ds.bounds, densify_pts=31)
        subset = gpd.read_file(UKCEH_GPKG, layer="crop_map_2024",
                               columns=["crop_name", "geometry"], bbox=bounds)
        subset = subset.loc[subset.crop_name.isin(S2_CLASSES)].copy()
        if subset.empty:
            pd.DataFrame(columns=["local_row", "local_col", "row", "col", "x", "y",
                                  "crop_class", "crop_area_fraction"]).to_parquet(cache, index=False)
            return pd.read_parquet(cache)
        subset = subset.to_crs(crs)
        shapes = ((geom, S2_CLASSES.index(name) + 1)
                  for geom, name in zip(subset.geometry, subset.crop_name)
                  if geom is not None and not geom.is_empty)
        fine = rasterize(shapes, out_shape=(h * SUBPIXELS, w * SUBPIXELS),
                         transform=transform * Affine.scale(1 / SUBPIXELS, 1 / SUBPIXELS),
                         fill=0, all_touched=False, dtype="uint8")
        fine = fine.reshape(h, SUBPIXELS, w, SUBPIXELS)
        records = []
        to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        for code, name in enumerate(S2_CLASSES, start=1):
            frac = np.count_nonzero(fine == code, axis=(1, 3)).astype(np.float32) / (SUBPIXELS * SUBPIXELS)
            rr, cc = np.where(frac > 0)
            if not len(rr):
                continue
            row0 = int(round((Y0 - transform.f) / RES))
            col0 = int(round((transform.c - X0) / RES))
            global_rows = row0 + rr
            global_cols = col0 + cc

            # The geographic request tiles do not meet exactly at their edges
            # after clipping to the MODIS sinusoidal grid. Choose a single owner
            # for every global MODIS pixel: use its nominal lon/lat tile when
            # that tile actually contains the pixel, otherwise fall back to a
            # tile whose raster footprint does. This fills edge belts while
            # preventing duplicate area at overlapping tile boundaries.
            gx = X0 + (global_cols + 0.5) * RES
            gy = Y0 - (global_rows + 0.5) * RES
            lon, lat = to_ll.transform(gx, gy)
            lon = np.asarray(lon)
            lat = np.asarray(lat)
            nominal_x = np.floor((lon + 10.0) / 2.5) * 2.5 - 10.0
            nominal_y = np.floor((lat - 45.0) / 2.5) * 2.5 + 45.0
            nominal = np.asarray([tile_label((x, y)) for x, y in zip(nominal_x, nominal_y)])

            owner_tile = np.full(len(rr), "", dtype=object)
            for label, (rmin, rmax, cmin, cmax) in coverage.items():
                covers = ((global_rows >= rmin) & (global_rows <= rmax) &
                          (global_cols >= cmin) & (global_cols <= cmax))
                take = covers & (owner_tile == "")
                owner_tile[take] = label
                nominal_here = ((nominal == label) & covers)
                owner_tile[nominal_here] = label
            owner = owner_tile == tile_label(key)
            pixel_frac = frac[rr, cc]
            rr, cc, gx, gy, lon, lat, frac = (
                rr[owner], cc[owner], gx[owner], gy[owner], lon[owner], lat[owner], pixel_frac[owner]
            )
            if not len(rr):
                continue
            records.append(pd.DataFrame({
                "local_row": rr.astype(np.int32), "local_col": cc.astype(np.int32),
                "row": (row0 + rr).astype(np.int32), "col": (col0 + cc).astype(np.int32),
                "x": gx.astype(np.float32), "y": gy.astype(np.float32),
                "longitude": lon.astype(np.float32),
                "latitude": lat.astype(np.float32),
                "crop_class": name, "crop_area_fraction": frac.astype(np.float32),
            }))
    result = pd.concat(records, ignore_index=True) if records else pd.DataFrame(
        columns=["local_row", "local_col", "row", "col", "x", "y", "crop_class", "crop_area_fraction"])
    result.to_parquet(cache, index=False, compression="zstd")
    return result


def tile_factor_arrays(fractions: pd.DataFrame, calibrators: dict):
    result = {}
    if fractions.empty:
        return result
    xy_all = fractions[["x", "y"]].to_numpy(np.float64)
    for season in SEASONS:
        lai = np.full(len(fractions), np.nan, dtype=np.float32)
        fapar = np.full(len(fractions), np.nan, dtype=np.float32)
        dist = np.full(len(fractions), np.nan, dtype=np.float32)
        for crop in fractions.crop_class.unique():
            positions = np.flatnonzero(fractions.crop_class.to_numpy() == crop)
            item = calibrators.get((crop, season), {})
            for variable, dest in (("LAI", lai), ("FAPAR", fapar)):
                source = item.get(variable)
                if source is None:
                    continue
                tree, ratios, _ids, _xy = source
                distance, nearest = tree.query(xy_all[positions], k=1, workers=-1)
                dest[positions] = ratios[nearest]
                if variable == "LAI":
                    dist[positions] = (distance / 1000).astype(np.float32)
        result[season] = (lai, fapar, dist)
    return result


def safe_values(arr: np.ma.MaskedArray, band_position: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    if band_position >= arr.shape[0]:
        return np.full(len(rows), np.nan, dtype=np.float32)
    v = np.ma.filled(arr[band_position, rows, cols], np.nan).astype(np.float32)
    return v


def parquet_writer(path: Path, schema: pa.Schema, force: bool):
    if path.exists() and not force and path.stat().st_size > 100:
        return None, None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.unlink(missing_ok=True)
    return pq.ParquetWriter(tmp, schema, compression="zstd", use_dictionary=True), tmp


def append_frame(writer, frame: pd.DataFrame, schema: pa.Schema):
    if writer is None or frame.empty:
        return
    table = pa.Table.from_pandas(frame, schema=schema, preserve_index=False, safe=False)
    writer.write_table(table, row_group_size=100_000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Rebuild existing cache and output files")
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2024)
    ap.add_argument("--tiles", nargs="*", help="Optional tile labels such as 0_50 for a pilot")
    ap.add_argument("--max-tiles", type=int, help="Optional tile limit for a pilot")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT / "cache/crop_fractions_10x"
    up_dir = OUT / "upscaled"
    sample_dir = OUT / "samples"
    summary_dir = OUT / "tile_summaries"
    for d in (cache_dir, up_dir, sample_dir, summary_dir):
        d.mkdir(parents=True, exist_ok=True)

    samples = pd.read_csv(SAMPLE_CSV).sort_values("sample_id").reset_index(drop=True)
    samples["_tile"] = sample_tile_keys(samples)
    crops_s2, calibrators = read_s2_and_calibrators(samples)
    factors_csv = OUT / "s2_crop_pixel_calibration_factors_2400_2024.csv"
    factors = crops_s2[["sample_id", "row", "col", "crop_class", "season", "area_fraction",
                        "pixel_LAI", "pixel_FAPAR", "S2_LAI_mean", "S2_FAPAR_mean",
                        "S2_to_pixel_LAI_ratio", "S2_to_pixel_FAPAR_ratio"]]
    factors.to_csv(factors_csv, index=False)

    base_files = sorted((MODIS_ROOT / "2024" / "week_001").glob("modis_*.tif"))
    if not base_files:
        raise FileNotFoundError("No MODIS weekly tiles found")
    all_base_files = list(base_files)
    grid_coverage = tile_grid_coverage(all_base_files)
    if args.tiles:
        wanted = set(args.tiles)
        base_files = [p for p in base_files if tile_label(tile_key(p)) in wanted]
    if args.max_tiles is not None:
        base_files = base_files[:args.max_tiles]
    if not base_files:
        raise ValueError("Tile filter selected no MODIS tiles")
    full_run = (args.start_year == 2016 and args.end_year == 2024 and len(base_files) == len(all_base_files))
    # Source classes/ratios are from the 2024 seasonal Sentinel-2 experiment.
    meta = {
        "sample_pixels": int(len(samples)), "period": [args.start_year, args.end_year],
        "modis_weekly_tile_count": len(base_files), "modis_grid": "MODIS sinusoidal, 463.3127 m",
        "crop_fraction_source": str(UKCEH_GPKG), "crop_fraction_year": 2024,
        "crop_fraction_method": f"UKCEH 2024 polygon rasterization to aligned {SUBPIXELS}x subpixels (1% steps); unique global MODIS row/column ownership with footprint fallback at tile edges",
        "tile_edge_handling": "Pixels are assigned to their nominal geographic tile when its MODIS raster footprint contains the global pixel; otherwise they are assigned to a tile whose footprint does contain it. This prevents edge gaps and duplicate pixel-crop records.",
        "calibration": "2024 seasonal S2 crop-region mean / whole MODIS-pixel S2 mean; nearest same-class calibration pixel",
        "calibration_seasons": list(SEASONS),
        "modis_input_bands": {"1": "MCD15A3H Lai raw x0.1", "2": "MCD15A3H Fpar raw x0.01",
                              "3": "weekly mean FparLai_QC (not used for QA masking)",
                              "5/6": "MOD09GA red/nir raw x0.0001", "7": "weekly MOD09GA EVI2", "8": "valid reflectance observation count"},
        "limits": ["Weekly MODIS LAI/FAPAR input tiles were composited without QA masking; fill/range checks are applied locally.",
                   "Seasonal 2024 S2 calibration factors are repeated for all MODIS years.",
                   "Crop fractions cover mapped UKCEH Crop classes only; other surfaces remain unallocated.",
                   "Solar panels are excluded from crop-specific LAI/FAPAR outputs."],
    }
    (OUT / "processing_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    sample_factor = {}
    for r in crops_s2.itertuples(index=False):
        sample_factor[(str(r.sample_id), str(r.crop_class), str(r.season))] = (
            float(r.S2_to_pixel_LAI_ratio) if pd.notna(r.S2_to_pixel_LAI_ratio) else np.nan,
            float(r.S2_to_pixel_FAPAR_ratio) if pd.notna(r.S2_to_pixel_FAPAR_ratio) else np.nan,
            float(r.area_fraction) if pd.notna(r.area_fraction) else np.nan,
        )

    sample_groups = {k: v for k, v in samples.groupby("_tile")}
    tile_done = 0
    for template in base_files:
        key = tile_key(template)
        label = tile_label(key)
        fractions = crop_fraction_table(template, key, cache_dir, grid_coverage, force=args.force)
        factors_by_season = tile_factor_arrays(fractions, calibrators)
        sgroup = sample_groups.get(label, samples.iloc[0:0])
        if fractions.empty and sgroup.empty:
            print(f"Skipping tile {label}: no UKCEH crop pixels or calibration samples", flush=True)
            continue
        with rasterio.open(template) as base_ds:
            h, w, transform = base_ds.height, base_ds.width, base_ds.transform
            row0, col0 = int(round((Y0 - transform.f) / RES)), int(round((transform.c - X0) / RES))
        # Fractions must share the source raster's exact native grid.
        for year in range(args.start_year, args.end_year + 1):
            up_path = up_dir / f"modis_{label}_{year}_crop_weekly.parquet"
            sm_path = sample_dir / f"modis_{label}_{year}_samples_weekly.parquet"
            sum_path = summary_dir / f"modis_{label}_{year}_summary.csv"
            up_writer, up_tmp = parquet_writer(up_path, UPSCALE_SCHEMA, args.force)
            sm_writer, sm_tmp = parquet_writer(sm_path, SAMPLE_SCHEMA, args.force)
            if up_writer is None and sm_writer is None and sum_path.exists():
                tile_done += 1
                continue
            # If only one output is missing, regenerate both to keep them aligned.
            if up_writer is None or sm_writer is None:
                if up_writer is not None:
                    up_writer.close(); up_tmp.unlink(missing_ok=True)
                if sm_writer is not None:
                    sm_writer.close(); sm_tmp.unlink(missing_ok=True)
                up_writer, up_tmp = parquet_writer(up_path, UPSCALE_SCHEMA, True)
                sm_writer, sm_tmp = parquet_writer(sm_path, SAMPLE_SCHEMA, True)
            summary = {}
            try:
                weeks = sorted((MODIS_ROOT / str(year)).glob("week_*/" + template.name))
                for tif in weeks:
                    # Folder suffixes are the 1-based day-of-year at which each
                    # 7-day composite starts (001, 008, 015, ...), not week IDs.
                    doy_start = int(tif.parent.name.split("_")[1])
                    day = date(year, 1, 1) + timedelta(days=doy_start - 1)
                    week = (doy_start - 1) // 7 + 1
                    season = season_for(day)
                    with rasterio.open(tif) as ds:
                        if ds.height != h or ds.width != w or not np.allclose(tuple(ds.transform), tuple(transform), atol=1e-5):
                            raise RuntimeError(f"MODIS grid changed within tile {label}, {year}, {week}")
                        arr = ds.read(masked=True).astype(np.float32)

                    # Local extraction for the 2,400 calibration pixels.
                    if len(sgroup):
                        sr = sgroup.row.to_numpy(np.int32) - row0
                        sc = sgroup.col.to_numpy(np.int32) - col0
                        inside = (sr >= 0) & (sr < h) & (sc >= 0) & (sc < w)
                        if inside.any():
                            ss = sgroup.loc[inside].copy()
                            rr, cc = sr[inside], sc[inside]
                            lai = safe_values(arr, 0, rr, cc) / 10.0
                            fapar = safe_values(arr, 1, rr, cc) / 100.0
                            lai[(lai < 0) | (lai > 10)] = np.nan
                            fapar[(fapar < 0) | (fapar > 1)] = np.nan
                            evi = safe_values(arr, 6, rr, cc)
                            obs = safe_values(arr, 7, rr, cc)
                            sample_rows = []
                            for j, sr_row in enumerate(ss.itertuples(index=False)):
                                sid = str(sr_row.sample_id)
                                sample_crops = crops_s2[(crops_s2.sample_id == sid) & (crops_s2.season == season)]
                                if sample_crops.empty:
                                    sample_rows.append({
                                        "date": day, "year": year, "week": week, "sample_id": sid,
                                        "row": int(sr_row.row), "col": int(sr_row.col),
                                        "dominant_crop": sr_row.crop_class, "region": sr_row.region,
                                        "crop_class": "ALL_PIXEL", "crop_area_fraction": 1.0,
                                        "MODIS_LAI_m2_m2": lai[j], "MODIS_FAPAR": fapar[j],
                                        "MODIS_EVI2": evi[j], "MODIS_valid_reflectance_obs": obs[j],
                                        "S2_to_pixel_LAI_ratio": 1.0, "S2_to_pixel_FAPAR_ratio": 1.0,
                                        "crop_LAI_m2_m2": lai[j], "crop_FAPAR": fapar[j],
                                    })
                                else:
                                    for cr in sample_crops.itertuples(index=False):
                                        lr, fr, area = sample_factor.get((sid, str(cr.crop_class), season), (np.nan, np.nan, np.nan))
                                        cl = lai[j] * lr if np.isfinite(lai[j]) and np.isfinite(lr) else np.nan
                                        cf = fapar[j] * fr if np.isfinite(fapar[j]) and np.isfinite(fr) else np.nan
                                        sample_rows.append({
                                            "date": day, "year": year, "week": week, "sample_id": sid,
                                            "row": int(sr_row.row), "col": int(sr_row.col),
                                            "dominant_crop": sr_row.crop_class, "region": sr_row.region,
                                            "crop_class": str(cr.crop_class), "crop_area_fraction": area,
                                            "MODIS_LAI_m2_m2": lai[j], "MODIS_FAPAR": fapar[j],
                                            "MODIS_EVI2": evi[j], "MODIS_valid_reflectance_obs": obs[j],
                                            "S2_to_pixel_LAI_ratio": lr, "S2_to_pixel_FAPAR_ratio": fr,
                                            "crop_LAI_m2_m2": min(max(cl, 0.0), 10.0) if np.isfinite(cl) else np.nan,
                                            "crop_FAPAR": min(max(cf, 0.0), 1.0) if np.isfinite(cf) else np.nan,
                                        })
                            append_frame(sm_writer, pd.DataFrame(sample_rows), SAMPLE_SCHEMA)

                    # Full crop-covered pixel time series from local rasters.
                    if not fractions.empty:
                        rr = fractions.local_row.to_numpy(np.int32)
                        cc = fractions.local_col.to_numpy(np.int32)
                        lai = safe_values(arr, 0, rr, cc) / 10.0
                        fapar = safe_values(arr, 1, rr, cc) / 100.0
                        lai[(lai < 0) | (lai > 10)] = np.nan
                        fapar[(fapar < 0) | (fapar > 1)] = np.nan
                        evi = safe_values(arr, 6, rr, cc)
                        obs = safe_values(arr, 7, rr, cc)
                        lr, fr, dist = factors_by_season[season]
                        crop_lai = lai * lr
                        crop_fapar = fapar * fr
                        crop_lai[(crop_lai < 0) | (crop_lai > 10)] = np.nan
                        crop_fapar[(crop_fapar < 0) | (crop_fapar > 1)] = np.nan
                        up_frame = pd.DataFrame({
                            "date": day, "year": year, "week": week,
                            "row": fractions.row.to_numpy(np.int32), "col": fractions.col.to_numpy(np.int32),
                            "longitude": fractions.longitude.to_numpy(np.float32),
                            "latitude": fractions.latitude.to_numpy(np.float32),
                            "crop_class": fractions.crop_class.to_numpy(str),
                            "crop_area_fraction": fractions.crop_area_fraction.to_numpy(np.float32),
                            "MODIS_LAI_m2_m2": lai, "MODIS_FAPAR": fapar,
                            "MODIS_EVI2": evi, "MODIS_valid_reflectance_obs": obs,
                            "S2_to_pixel_LAI_ratio": lr, "S2_to_pixel_FAPAR_ratio": fr,
                            "calibration_distance_km": dist,
                            "crop_LAI_m2_m2": crop_lai, "crop_FAPAR": crop_fapar,
                        })
                        append_frame(up_writer, up_frame, UPSCALE_SCHEMA)

                        # Keep compact weekly, area-weighted summaries by crop.
                        valid_l = np.isfinite(crop_lai)
                        valid_f = np.isfinite(crop_fapar)
                        fracs = fractions.crop_area_fraction.to_numpy(np.float64)
                        pixel_ha = PIXEL_AREA_M2 / 10000.0
                        for crop in fractions.crop_class.unique():
                            ix = np.flatnonzero(fractions.crop_class.to_numpy() == crop)
                            key_sum = (day.isoformat(), str(crop))
                            acc = summary.setdefault(key_sum, np.zeros(7, dtype=np.float64))
                            a = fracs[ix] * pixel_ha
                            acc[0] += a.sum()
                            il = ix[valid_l[ix]]
                            if len(il):
                                al = fracs[il] * pixel_ha
                                acc[1] += np.sum(crop_lai[il] * al); acc[2] += al.sum()
                            iff = ix[valid_f[ix]]
                            if len(iff):
                                af = fracs[iff] * pixel_ha
                                acc[3] += np.sum(crop_fapar[iff] * af); acc[4] += af.sum()
                            ie = ix[np.isfinite(evi[ix])]
                            if len(ie):
                                ae = fracs[ie] * pixel_ha
                                acc[5] += np.sum(evi[ie] * ae); acc[6] += ae.sum()
                if up_writer is not None:
                    up_writer.close(); up_tmp.replace(up_path)
                if sm_writer is not None:
                    sm_writer.close(); sm_tmp.replace(sm_path)
            except Exception:
                if up_writer is not None:
                    up_writer.close()
                if sm_writer is not None:
                    sm_writer.close()
                raise
            sum_rows = []
            for (day_s, crop), a in summary.items():
                sum_rows.append({"date": day_s, "crop_class": crop, "mapped_crop_area_ha": a[0],
                                 "LAI_area_weighted_mean": a[1] / a[2] if a[2] else np.nan,
                                 "LAI_valid_area_ha": a[2], "FAPAR_area_weighted_mean": a[3] / a[4] if a[4] else np.nan,
                                 "FAPAR_valid_area_ha": a[4], "EVI2_area_weighted_mean": a[5] / a[6] if a[6] else np.nan,
                                 "EVI2_valid_area_ha": a[6]})
            pd.DataFrame(sum_rows).to_csv(sum_path, index=False)
            tile_done += 1
            print(f"Finished tile {label}, year {year}: {len(weeks)} weeks; crop pixels {fractions.row.nunique() if len(fractions) else 0}", flush=True)

    summaries = list(summary_dir.glob("*.csv"))
    if summaries and full_run:
        summary = pd.concat((pd.read_csv(p) for p in summaries), ignore_index=True)
        group_cols = ["date", "crop_class"]
        # Re-aggregate from stored tile means weighted by their valid mapped area.
        summary["LAI_area_sum"] = summary.LAI_area_weighted_mean * summary.LAI_valid_area_ha
        summary["FAPAR_area_sum"] = summary.FAPAR_area_weighted_mean * summary.FAPAR_valid_area_ha
        summary["EVI2_area_sum"] = summary.EVI2_area_weighted_mean * summary.EVI2_valid_area_ha
        combined = summary.groupby(group_cols, as_index=False).agg(
            mapped_crop_area_ha=("mapped_crop_area_ha", "sum"),
            LAI_area_sum=("LAI_area_sum", "sum"), LAI_valid_area_ha=("LAI_valid_area_ha", "sum"),
            FAPAR_area_sum=("FAPAR_area_sum", "sum"), FAPAR_valid_area_ha=("FAPAR_valid_area_ha", "sum"),
            EVI2_area_sum=("EVI2_area_sum", "sum"), EVI2_valid_area_ha=("EVI2_valid_area_ha", "sum"),
        )
        combined["LAI_area_weighted_mean"] = combined.LAI_area_sum / combined.LAI_valid_area_ha.replace(0, np.nan)
        combined["FAPAR_area_weighted_mean"] = combined.FAPAR_area_sum / combined.FAPAR_valid_area_ha.replace(0, np.nan)
        combined["EVI2_area_weighted_mean"] = combined.EVI2_area_sum / combined.EVI2_valid_area_ha.replace(0, np.nan)
        combined.to_csv(OUT / "gb_ukceh_crop_weekly_area_weighted_2016_2024.csv", index=False)

    if full_run:
        (OUT / "run_complete.json").write_text(json.dumps({
            "tile_count": len(base_files), "tile_year_products_expected": len(base_files) * (args.end_year - args.start_year + 1),
            "tile_years_processed_or_skipped": tile_done, "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2), encoding="utf-8")
    print(f"Complete. Outputs: {OUT}", flush=True)


if __name__ == "__main__":
    main()
