"""Download GB-native-grid daily ERA5-Land inputs matching FLUXNET Shuttle.

Source and variables exactly match submit_fluxnet_station_gee_exports.py.
Raw monthly CSV.gz downloads are resumable; a combined time x gridcell NetCDF
is written after every month succeeds.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import ee
import netCDF4 as nc
import numpy as np
import pandas as pd
import requests
import xarray as xr

from submit_fluxnet_station_gee_exports import ERA5_BANDS
from assemble_fluxnet_station_inputs import ERA5_UNITS


ROOT = Path(os.environ.get("CROP_RISK_ROOT", Path(__file__).resolve().parents[2]))
OUTPUT = ROOT / "data/raw/era5_land_gb"
START_YEAR = 2016
END_YEAR = 2024
EE_PROJECT = os.environ.get("EE_PROJECT")
SOURCE = "ECMWF/ERA5_LAND/DAILY_AGGR"
BOUNDARY_SOURCE = "FAO/GAUL/2015/level1: U.K. of Great Britain and Northern Ireland; England, Scotland, Wales (Northern Ireland excluded)"


def month_bounds(year: int, month: int) -> tuple[str, str]:
    start = pd.Timestamp(year, month, 1)
    return start.strftime("%Y-%m-%d"), (start + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")


def make_grid_points():
    gb = (ee.FeatureCollection("FAO/GAUL/2015/level1")
          .filter(ee.Filter.eq("ADM0_NAME", "U.K. of Great Britain and Northern Ireland"))
          .filter(ee.Filter.inList("ADM1_NAME", ["England", "Scotland", "Wales"]))
          .geometry())
    reference = ee.Image(
        ee.ImageCollection(SOURCE).filterDate(f"{START_YEAR}-01-01", f"{START_YEAR}-01-02").first()
    ).select("temperature_2m")
    projection = reference.projection()
    grid = reference.sample(
        region=gb, projection=projection, geometries=True,
        dropNulls=True, tileScale=4,
    )

    def add_stable_coordinates(feature):
        xy = feature.geometry().coordinates()
        lon = ee.Number(xy.get(0))
        lat = ee.Number(xy.get(1))
        grid_id = lat.format("%.1f").cat("_").cat(lon.format("%.1f"))
        return feature.set({"grid_id": grid_id, "latitude": lat, "longitude": lon})

    grid = grid.map(add_stable_coordinates).select(["grid_id", "latitude", "longitude"])
    return gb, projection, grid


def monthly_rows(year: int, month: int, gb, projection, grid):
    start, end = month_bounds(year, month)
    images = ee.ImageCollection(SOURCE).filterDate(start, end).select(ERA5_BANDS)

    def extract(image):
        date_string = image.date().format("YYYY-MM-dd")
        samples = image.sampleRegions(
            collection=grid,
            properties=["grid_id", "latitude", "longitude"],
            projection=projection,
            geometries=False,
            tileScale=4,
        )
        return samples.map(lambda feature: feature.set("date", date_string))

    rows = images.map(extract).flatten()
    return rows, ["grid_id", "date", "latitude", "longitude", *ERA5_BANDS]


def valid_gzip_csv(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        return header == ["grid_id", "date", "latitude", "longitude", *ERA5_BANDS]
    except Exception:
        return False


def download_month(job, gb, projection, grid, output: Path, retries: int = 5):
    year, month = job
    target = output / "monthly_csv" / f"era5_land_gb_{year}_{month:02d}.csv.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    if valid_gzip_csv(target):
        return {"year": year, "month": month, "status": "skipped", "bytes": target.stat().st_size}
    error = None
    for attempt in range(1, retries + 1):
        part = target.with_suffix(target.suffix + ".part")
        try:
            rows, selectors = monthly_rows(year, month, gb, projection, grid)
            url = rows.getDownloadURL(filetype="csv", selectors=selectors, filename=target.stem)
            with requests.get(url, stream=True, timeout=(60, 900)) as response:
                response.raise_for_status()
                with gzip.open(part, "wb", compresslevel=6) as dst:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            dst.write(chunk)
            if not valid_gzip_csv(part):
                raise IOError("Downloaded CSV.gz is empty or has an unexpected header")
            os.replace(part, target)
            # Record row count for completeness checks without loading the whole month.
            row_count = sum(1 for _ in gzip.open(target, "rt", encoding="utf-8")) - 1
            return {"year": year, "month": month, "status": "downloaded", "rows": row_count,
                    "bytes": target.stat().st_size, "file": str(target)}
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            part.unlink(missing_ok=True)
            time.sleep(min(60, 2 ** attempt))
    return {"year": year, "month": month, "status": "failed", "bytes": 0, "error": error}


def build_netcdf(output: Path, start_year: int, end_year: int, grid, projection_info: dict):
    files = [output / "monthly_csv" / f"era5_land_gb_{year}_{month:02d}.csv.gz"
             for year in range(start_year, end_year + 1) for month in range(1, 13)]
    missing = [str(path) for path in files if not valid_gzip_csv(path)]
    if missing:
        raise RuntimeError(f"Cannot build NetCDF; {len(missing)} monthly CSVs are missing or invalid")

    first = pd.read_csv(files[0], compression="gzip", usecols=["grid_id", "latitude", "longitude"])
    grid_meta = first.drop_duplicates("grid_id").sort_values("grid_id").reset_index(drop=True)
    grid_ids = grid_meta.grid_id.astype(str).tolist()
    grid_index = {value: i for i, value in enumerate(grid_ids)}
    dates = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-31", freq="D")
    date_index = {value.strftime("%Y-%m-%d"): i for i, value in enumerate(dates)}

    out_nc = ROOT / "data/processed" / f"ERA5-Land-daily-GB_{start_year}_{end_year}.nc"
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    temp = out_nc.with_suffix(out_nc.suffix + ".part")
    temp.unlink(missing_ok=True)
    ds = nc.Dataset(temp, "w", format="NETCDF4")
    try:
        ds.createDimension("time", len(dates))
        ds.createDimension("gridcell", len(grid_ids))
        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2000-01-01 00:00:00"
        t.calendar = "standard"
        t[:] = nc.date2num(dates.to_pydatetime(), t.units, t.calendar)
        gid = ds.createVariable("grid_id", str, ("gridcell",))
        gid[:] = np.asarray(grid_ids, dtype=object)
        lat = ds.createVariable("latitude", "f4", ("gridcell",))
        lon = ds.createVariable("longitude", "f4", ("gridcell",))
        lat.units, lon.units = "degrees_north", "degrees_east"
        lat[:] = grid_meta.latitude.to_numpy(np.float32)
        lon[:] = grid_meta.longitude.to_numpy(np.float32)
        variables = {}
        for name in ERA5_BANDS:
            variables[name] = ds.createVariable(
                name, "f4", ("time", "gridcell"), zlib=True, complevel=4,
                chunksizes=(min(31, len(dates)), min(512, len(grid_ids))), fill_value=np.float32(-9999),
            )
            variables[name].units = ERA5_UNITS[name]
        ds.source = SOURCE
        ds.source_projection = json.dumps(projection_info)
        ds.spatial_resolution = "Native ERA5-Land grid: 0.1 degree (~9 km nominal; geographic grid)"
        ds.spatial_extent = "Great Britain: England, Scotland and Wales; Northern Ireland excluded"
        ds.boundary_source = BOUNDARY_SOURCE
        ds.temporal_coverage = f"{dates[0].date()} to {dates[-1].date()}"
        ds.variable_note = "Raw ERA5-Land daily aggregates, same 19 bands and units as the FLUXNET Shuttle station NetCDF."

        for path in files:
            frame = pd.read_csv(path, compression="gzip")
            frame["date"] = pd.to_datetime(frame.date).dt.strftime("%Y-%m-%d")
            frame["gridcell"] = frame.grid_id.astype(str).map(grid_index)
            if frame.gridcell.isna().any():
                raise RuntimeError(f"Unexpected grid_id in {path.name}")
            # Use the first row's year/month to make a complete daily index.
            stamp = pd.Timestamp(frame.date.iloc[0])
            month_dates = pd.date_range(stamp.replace(day=1), stamp + pd.offsets.MonthEnd(0), freq="D")
            wide = (frame.set_index(["date", "gridcell"])[ERA5_BANDS]
                    .to_xarray()
                    .rename({"date": "time", "gridcell": "gridcell"})
                    .reindex(time=month_dates.strftime("%Y-%m-%d").to_numpy(), gridcell=np.arange(len(grid_ids))))
            lo = date_index[month_dates[0].strftime("%Y-%m-%d")]
            hi = lo + len(month_dates)
            for name in ERA5_BANDS:
                values = np.asarray(wide[name].values, dtype=np.float32)
                values[~np.isfinite(values)] = -9999.0
                variables[name][lo:hi, :] = values
            print(f"Assembled {path.name}: {len(frame):,} rows", flush=True)
    finally:
        ds.close()
    os.replace(temp, out_nc)
    return out_nc, len(grid_ids), len(dates)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, default=START_YEAR)
    parser.add_argument("--end-year", type=int, default=END_YEAR)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--project", default=EE_PROJECT)
    args = parser.parse_args()
    if args.start_year < 2000 or args.end_year > 2025 or args.end_year < args.start_year:
        raise ValueError("Choose a valid ERA5-Land period from 2000 through 2025")
    output = OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=args.project)
    gb, projection, grid = make_grid_points()
    grid_count = grid.size().getInfo()
    projection_info = projection.getInfo()
    print(f"GB ERA5-Land native cells: {grid_count}; projection: {projection_info}", flush=True)

    jobs = [(year, month) for year in range(args.start_year, args.end_year + 1)
            for month in range(1, 13)]
    manifest = output / "download_manifest.csv"
    event_file = output / "download_events.jsonl"
    results = []
    lock = Lock()
    with event_file.open("a", encoding="utf-8") as log:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(download_month, job, gb, projection, grid, output): job for job in jobs}
            for n, future in enumerate(as_completed(futures), 1):
                result = future.result()
                results.append(result)
                with lock:
                    log.write(json.dumps(result) + "\n")
                    log.flush()
                print(f"[{n}/{len(jobs)}] {result['status']} {result['year']}-{result['month']:02d} "
                      f"rows={result.get('rows', 'cached')} bytes={result['bytes']:,}", flush=True)
    result_frame = pd.DataFrame(results).sort_values(["year", "month"])
    result_frame.to_csv(manifest, index=False)
    failures = int(result_frame.status.eq("failed").sum())
    summary = {
        "source": SOURCE, "period": [args.start_year, args.end_year],
        "gb_native_grid_cells": int(grid_count), "daily_bands": ERA5_BANDS,
        "monthly_jobs": len(jobs), "status_counts": result_frame.status.value_counts().to_dict(),
        "download_bytes": int(result_frame.bytes.sum()), "failed_months": failures,
        "monthly_csv_directory": str(output / "monthly_csv"),
    }
    (output / "download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failures:
        raise RuntimeError(f"{failures} ERA5-Land months failed; rerun to retry incomplete months")
    out_nc, ngrid, ntime = build_netcdf(output, args.start_year, args.end_year, grid, projection_info)
    summary["netcdf"] = str(out_nc)
    summary["netcdf_gridcells"] = ngrid
    summary["netcdf_days"] = ntime
    (output / "download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Created {out_nc} ({ngrid:,} native grid cells x {ntime:,} days)", flush=True)


if __name__ == "__main__":
    main()
