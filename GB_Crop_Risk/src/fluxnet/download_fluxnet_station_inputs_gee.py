"""Directly download monthly GEE tables for FLUXNET Shuttle sites.

Uses read-only Earth Engine credentials and avoids Google Drive export scope.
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
import pandas as pd
import requests

from submit_fluxnet_station_gee_exports import (
    ERA5_BANDS, dated_samples, evi_image, feature_collection, lai_image,
)


def month_bounds(year: int, month: int) -> tuple[str, str]:
    start = pd.Timestamp(year, month, 1)
    end = start + pd.offsets.MonthBegin(1)
    return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")


def collection_rows(product: str, start: str, end: str, sites: ee.FeatureCollection):
    if product == "evi2":
        bands, scale = ["R", "NIR", "EVI2"], 500
        coll = ee.ImageCollection("MODIS/061/MCD43A4").filterDate(start, end).map(evi_image)
    elif product == "lai_fapar":
        bands, scale = ["LAI", "FAPAR"], 500
        coll = ee.ImageCollection("MODIS/061/MCD15A3H").filterDate(start, end).map(lai_image)
    elif product == "era5":
        bands, scale = ERA5_BANDS, 11132
        coll = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterDate(start, end).select(bands)
    else:
        raise ValueError(product)
    rows = coll.map(lambda im: dated_samples(im, sites, scale, bands)).flatten()
    return rows, ["ID", "date", *bands]


def valid_gzip_csv(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 50:
        return False
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return f.readline().startswith("ID,date,")
    except Exception:
        return False


def download_one(job, sites, output: Path, retries: int = 5):
    product, year, month = job
    target = output / product / f"fluxnet_shuttle_{product}_{year}_{month:02d}.csv.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    if valid_gzip_csv(target):
        return {"product": product, "year": year, "month": month, "status": "skipped", "file": str(target), "bytes": target.stat().st_size}
    start, end = month_bounds(year, month)
    error = None
    for attempt in range(1, retries + 1):
        part = target.with_suffix(target.suffix + ".part")
        try:
            rows, selectors = collection_rows(product, start, end, sites)
            url = rows.getDownloadURL(filetype="csv", selectors=selectors, filename=target.stem)
            with requests.get(url, stream=True, timeout=(60, 900)) as response:
                response.raise_for_status()
                with gzip.open(part, "wb", compresslevel=6) as dst:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            dst.write(chunk)
            if not valid_gzip_csv(part):
                raise IOError("Downloaded table is empty or has an unexpected header")
            os.replace(part, target)
            return {"product": product, "year": year, "month": month, "status": "downloaded", "file": str(target), "bytes": target.stat().st_size}
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            part.unlink(missing_ok=True)
            time.sleep(min(60, 2 ** attempt))
    return {"product": product, "year": year, "month": month, "status": "failed", "file": str(target), "bytes": 0, "error": error}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--project", default=os.environ.get("EE_PROJECT"))
    p.add_argument("--start-year", type=int, default=2000)
    p.add_argument("--end-year", type=int, default=2025)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--products", nargs="+", choices=["evi2", "lai_fapar", "era5"], default=["evi2", "lai_fapar", "era5"])
    args = p.parse_args()

    ee.Initialize(project=args.project)
    meta = pd.read_csv(args.metadata)
    sites = feature_collection(meta)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    jobs = [(product, year, month) for year in range(args.start_year, args.end_year + 1) for month in range(1, 13) for product in args.products]
    event_file = output / "download_events.jsonl"
    results, lock = [], Lock()
    with event_file.open("a", encoding="utf-8") as log:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(download_one, job, sites, output): job for job in jobs}
            for n, future in enumerate(as_completed(futures), 1):
                result = future.result()
                with lock:
                    results.append(result)
                    log.write(json.dumps(result) + "\n")
                    log.flush()
                print(f"[{n}/{len(jobs)}] {result['status']} {result['product']} {result['year']}-{result['month']:02d}", flush=True)
    frame = pd.DataFrame(results)
    frame.to_csv(output / "download_manifest.csv", index=False)
    summary = {"jobs": len(jobs), "status_counts": frame.status.value_counts().to_dict(), "bytes": int(frame.bytes.sum())}
    (output / "download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
