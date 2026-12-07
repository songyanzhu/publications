"""Extract seasonal Sentinel-2 SNAP LAI/FAPAR for 2,400 MODIS samples.

The script generalises the one-MODIS-pixel experiment. It first intersects the
2024 UKCEH crop polygons with every selected native MODIS pixel. It then sends
spatially local batches of whole-pixel and crop-intersection geometries to GEE
and downloads only seasonal summary tables, rather than Sentinel-2 imagery.

Outputs are resumable: every batch/season is a separate CSV. Run with
``--prepare-only`` to build local geometries, or ``--max-batches 1`` for a cheap
end-to-end test before the full extraction.
"""
from __future__ import annotations
import os

import argparse
import json
import math
import sys
import time
from datetime import date
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from shapely.geometry import box, mapping
from shapely.ops import transform as shp_transform, unary_union

ROOT = Path(os.environ.get("CROP_RISK_ROOT", Path(__file__).resolve().parents[2]))
PROJECT = os.environ["EE_PROJECT"]
YEAR = 2024
SAMPLE_CSV = ROOT / "outputs/gb_crop_lai_decomposition/gb_2400_modis_pixel_stratified_sample.csv"
UKCEH = ROOT / "data/raw/ukceh_crops_2016_2024/lccm-2024_6501934/lccm-2024_6501934.gpkg"
OUT = ROOT / "outputs/gb_crop_lai_decomposition/s2_seasonal_2400_2024"
REGIONS_GPKG = OUT / "sample_crop_regions.gpkg"
REGIONS_META = OUT / "sample_crop_regions.metadata.json"
COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"

PIXEL_SIZE = 463.3127165
X_ORIGIN = -20015109.354
Y_ORIGIN = 10007554.677003
SINU = CRS.from_proj4("+proj=sinu +R=6371007.181 +nadgrids=@null +wktext +units=m +no_defs")
TO_BNG = Transformer.from_crs(SINU, "EPSG:27700", always_xy=True)
TO_WGS = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)

SEASONS = {
    "winter": (date(2023, 12, 1), date(2024, 3, 1)),
    "spring": (date(2024, 3, 1), date(2024, 6, 1)),
    "summer": (date(2024, 6, 1), date(2024, 9, 1)),
    "autumn": (date(2024, 9, 1), date(2024, 12, 1)),
}

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_weekly_sentinel2_potato_tiles import SNAP_MODELS, run_snap_network  # noqa: E402


def modis_pixel_bng(row: int, col: int):
    x0 = X_ORIGIN + col * PIXEL_SIZE
    x1 = x0 + PIXEL_SIZE
    y1 = Y_ORIGIN - row * PIXEL_SIZE
    y0 = y1 - PIXEL_SIZE
    return shp_transform(TO_BNG.transform, box(x0, y0, x1, y1))


def prepare_regions(force: bool = False) -> gpd.GeoDataFrame:
    if REGIONS_GPKG.exists() and not force:
        return gpd.read_file(REGIONS_GPKG, layer="regions")
    OUT.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(SAMPLE_CSV)
    fields = gpd.read_file(UKCEH, columns=["crop_name", "geometry"]).to_crs(27700)
    sindex = fields.sindex
    records = []
    for i, s in enumerate(sample.itertuples(index=False), 1):
        pixel = modis_pixel_bng(int(s.row), int(s.col))
        pixel_area = pixel.area
        records.append({
            "sample_id": s.sample_id, "row": int(s.row), "col": int(s.col),
            "region_type": "pixel", "crop_class": "ALL_PIXEL",
            "area_fraction": 1.0, "geometry": pixel,
        })
        idx = sindex.query(pixel, predicate="intersects")
        if len(idx):
            subset = fields.iloc[np.asarray(idx, dtype=int)].copy()
            subset["clip"] = subset.geometry.intersection(pixel)
            subset["clip_area"] = subset["clip"].area
            subset = subset.loc[subset.clip_area > 0]
            for crop, group in subset.groupby("crop_name"):
                geom = unary_union(group["clip"].tolist())
                # Two metres removes needless polygon vertices while retaining
                # detail well below the 10 m Sentinel-2 reduction scale.
                geom = geom.simplify(2.0, preserve_topology=True)
                records.append({
                    "sample_id": s.sample_id, "row": int(s.row), "col": int(s.col),
                    "region_type": "crop", "crop_class": str(crop),
                    "area_fraction": float(group.clip_area.sum() / pixel_area),
                    "geometry": geom,
                })
        if i % 100 == 0:
            print(f"Prepared exact crop intersections for {i}/2400 pixels", flush=True)

    regions = gpd.GeoDataFrame(records, crs=27700)
    # Spatial ordering keeps each GEE batch geographically compact.
    centers = regions.loc[regions.region_type.eq("pixel"), ["sample_id", "geometry"]].copy()
    centers["center_x"] = centers.geometry.centroid.x
    centers["center_y"] = centers.geometry.centroid.y
    centers["spatial_key"] = (np.floor(centers["center_y"] / 100000).astype(int) * 1000
                              + np.floor(centers["center_x"] / 50000).astype(int))
    order = centers.sort_values(["spatial_key", "center_x", "center_y"]).sample_id.tolist()
    rank = {sid: n for n, sid in enumerate(order)}
    regions["spatial_rank"] = regions.sample_id.map(rank).astype(int)
    regions.to_file(REGIONS_GPKG, layer="regions", driver="GPKG")
    meta = {
        "year": YEAR, "sample_pixels": int(regions.sample_id.nunique()),
        "region_features": int(len(regions)),
        "crop_features": int(regions.region_type.eq("crop").sum()),
        "method": "Exact UKCEH polygon intersection with native MODIS pixel; geometry simplified 2 m for GEE",
    }
    REGIONS_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return regions


def add_biophysical(image: ee.Image, sensor: str) -> ee.Image:
    image = ee.Image(image)
    scl = image.select("SCL")
    clear = (scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.neq(8))
             .And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11)))
    raw = image.select(["B3", "B4", "B8"]).updateMask(clear)
    lai = run_snap_network(raw, SNAP_MODELS[(sensor, "LAI")])
    fapar = run_snap_network(raw, SNAP_MODELS[(sensor, "FAPAR")])
    return lai.addBands(fapar).copyProperties(image, ["system:time_start"])


def seasonal_image(start: date, stop: date, bounds: ee.Geometry):
    source = (ee.ImageCollection(COLLECTION)
              .filterDate(start.isoformat(), stop.isoformat())
              .filterBounds(bounds)
              .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 90)))
    a = source.filter(ee.Filter.eq("SPACECRAFT_NAME", "Sentinel-2A")).map(
        lambda image: add_biophysical(image, "S2A"))
    b = source.filter(ee.Filter.eq("SPACECRAFT_NAME", "Sentinel-2B")).map(
        lambda image: add_biophysical(image, "S2B"))
    processed = a.merge(b)
    return processed.median(), processed.size()


def ee_features(frame: gpd.GeoDataFrame) -> ee.FeatureCollection:
    features = []
    for r in frame.to_crs(4326).itertuples(index=False):
        geom = ee.Geometry(mapping(r.geometry), proj="EPSG:4326", geodesic=False)
        features.append(ee.Feature(geom, {
            "sample_id": r.sample_id, "row": int(r.row), "col": int(r.col),
            "region_type": r.region_type, "crop_class": r.crop_class,
            "area_fraction": float(r.area_fraction),
        }))
    return ee.FeatureCollection(features)


def extract_one(frame: gpd.GeoDataFrame, season: str, out_csv: Path, retries: int = 5):
    fc = ee_features(frame)
    start, stop = SEASONS[season]
    image, scene_count = seasonal_image(start, stop, fc.geometry().bounds())
    reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)
    result = image.reduceRegions(
        collection=fc, reducer=reducer, scale=10, crs="EPSG:27700", tileScale=4,
    ).map(lambda f: f.set({"season": season, "source_scene_count": scene_count}))
    last = None
    for attempt in range(retries):
        try:
            info = result.getInfo()
            rows = []
            for feature in info.get("features", []):
                p = feature.get("properties", {})
                rows.append({
                    "sample_id": p.get("sample_id"), "row": p.get("row"), "col": p.get("col"),
                    "region_type": p.get("region_type"), "crop_class": p.get("crop_class"),
                    "area_fraction": p.get("area_fraction"), "season": season,
                    "S2_LAI_mean": p.get("LAI_mean"), "S2_LAI_valid_10m": p.get("LAI_count"),
                    "S2_FAPAR_mean": p.get("FAPAR_mean"), "S2_FAPAR_valid_10m": p.get("FAPAR_count"),
                    "S2_source_scene_count": p.get("source_scene_count"),
                })
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            return len(rows)
        except Exception as exc:
            last = exc
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"GEE extraction failed for {season} {out_csv.name}: {last}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-pixels", type=int, default=20)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force-prepare", action="store_true")
    args = parser.parse_args()
    regions = prepare_regions(force=args.force_prepare)
    if args.prepare_only:
        print(f"Prepared {regions.sample_id.nunique()} pixels and {len(regions)} regions: {REGIONS_GPKG}")
        return

    ee.Initialize(project=PROJECT)
    ordered = (regions[["sample_id", "spatial_rank"]].drop_duplicates()
               .sort_values("spatial_rank").sample_id.tolist())
    batches = [ordered[i:i + args.batch_pixels] for i in range(0, len(ordered), args.batch_pixels)]
    if args.max_batches is not None:
        batches = batches[:args.max_batches]
    # Include batch size in the directory name so a small pilot cannot be
    # mistaken for a completed prefix of a later full run.
    batch_dir = OUT / f"batches_p{args.batch_pixels:03d}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    for bi, ids in enumerate(batches):
        frame = regions.loc[regions.sample_id.isin(ids)]
        for season in SEASONS:
            path = batch_dir / f"batch_{bi:04d}_{season}.csv"
            if path.exists() and path.stat().st_size > 50:
                continue
            try:
                n = extract_one(frame, season, path)
                print(f"batch {bi+1}/{len(batches)} {season}: {n} region rows", flush=True)
            except Exception as exc:
                failures.append({"batch": bi, "season": season, "error": str(exc)})
                print(f"FAILED batch {bi} {season}: {exc}", flush=True)
    manifest = {
        "year": YEAR, "sample_pixels_requested": len(ordered),
        "batch_pixels": args.batch_pixels, "batches_attempted": len(batches),
        "seasons": list(SEASONS), "failures": failures,
    }
    (OUT / "extraction_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
