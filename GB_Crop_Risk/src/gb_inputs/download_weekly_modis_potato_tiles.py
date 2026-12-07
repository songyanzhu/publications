"""Download weekly MODIS LAI/FPAR and reflectance/EVI2 GeoTIFF tiles from GEE.

Tiles span Great Britain and the Republic of Ireland surroundings; crop parcels
remain available locally for later spatial masking. The script is resumable.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import ee
import requests

ROOT = Path(os.environ.get("CROP_RISK_ROOT", Path(__file__).resolve().parents[2]))
OUT = ROOT / "data" / "raw" / "weekly_satellite" / "MODIS"
PROJECT = os.environ["EE_PROJECT"]
TILES = [(x, y) for x in (-10, -7.5, -5, -2.5, 0, 2.5)
         for y in (45, 47.5, 50, 52.5, 55, 57.5)]
LAI_COLLECTION = "MODIS/061/MCD15A3H"
REFL_COLLECTION = "MODIS/061/MOD09GA"


def weeks(year: int):
    start = date(year, 1, 1)
    end = date(year + 1, 1, 1)
    while start < end:
        stop = min(start + timedelta(days=7), end)
        yield start, stop
        start = stop


def weekly_image(start: date, stop: date, has_reflectance: bool = True) -> ee.Image:
    ds, de = start.isoformat(), stop.isoformat()
    lai_ic = ee.ImageCollection(LAI_COLLECTION).filterDate(ds, de)
    lai = lai_ic.select(["Lai", "Fpar", "FparLai_QC", "FparExtra_QC"]).mean().toFloat()
    if has_reflectance:
        raw = ee.ImageCollection(REFL_COLLECTION).filterDate(ds, de).map(mask_mod09)
        refl = raw.select(["red", "nir"]).median().toFloat()
        count = raw.select("red").count().rename("valid_obs").toFloat()
        red = refl.select("red").multiply(0.0001)
        nir = refl.select("nir").multiply(0.0001)
        evi2 = nir.subtract(red).multiply(2.5).divide(nir.add(red.multiply(2.4)).add(1)).rename("EVI2")
        refl = refl.rename(["red_reflectance_raw", "nir_reflectance_raw"])
    else:
        projection = ee.Projection("SR-ORG:6974", [463.3127165, 0, -20015109.354, 0, -463.3127165, 10007554.677003])
        mask = ee.Image.constant(0).setDefaultProjection(projection)
        refl = (ee.Image.constant([0, 0]).rename(["red_reflectance_raw", "nir_reflectance_raw"])
                .setDefaultProjection(projection).updateMask(mask))
        evi2 = ee.Image.constant(0).rename("EVI2").setDefaultProjection(projection).updateMask(mask)
        count = ee.Image.constant(0).rename("valid_obs").setDefaultProjection(projection)
    return lai.addBands(refl).addBands(evi2.toFloat()).addBands(count)


def mask_mod09(image: ee.Image) -> ee.Image:
    state = image.select("state_1km")
    qa = image.select("QC_500m")
    cloud_state = state.bitwiseAnd(3).eq(0)
    shadow = state.rightShift(2).bitwiseAnd(1).eq(0)
    cirrus = state.rightShift(8).bitwiseAnd(3).eq(0)
    cloud = state.rightShift(10).bitwiseAnd(1).eq(0)
    snow = state.rightShift(12).bitwiseAnd(1).eq(0)
    adjacent = state.rightShift(13).bitwiseAnd(1).eq(0)
    red = image.select("sur_refl_b01")
    nir = image.select("sur_refl_b02")
    qa_red = qa.rightShift(2).bitwiseAnd(15).eq(0)
    qa_nir = qa.rightShift(6).bitwiseAnd(15).eq(0)
    good = cloud_state.And(shadow).And(cirrus).And(cloud).And(snow).And(adjacent).And(qa_red).And(qa_nir)
    return red.rename("red").addBands(nir.rename("nir")).updateMask(good)


def download_one(year: int, start: date, stop: date, x: int, y: int) -> tuple[Path, int]:
    path = OUT / str(year) / f"week_{start.strftime('%j')}" / f"modis_{x}_{y}.tif"
    if path.exists() and path.stat().st_size > 0:
        return path, 0
    region = [x, y, x + 2.5, y + 2.5]
    image = weekly_image(start, stop)
    missing_reflectance = False
    last = None
    for attempt in range(5):
        try:
            url = image.getDownloadURL({"region": region, "scale": 463.3127165,
                                        "crs": "SR-ORG:6974", "format": "GEO_TIFF"})
            response = requests.get(url, timeout=(30, 240))
            if response.status_code >= 400:
                detail = response.text[:1200]
                if (not missing_reflectance and response.status_code == 400
                        and "Expected a homogeneous image collection" in detail
                        and "MaskOnly" in detail):
                    missing_reflectance = True
                    image = weekly_image(start, stop, has_reflectance=False)
                    continue
                raise RuntimeError(f"HTTP {response.status_code}: {detail}")
            content = response.content
            if content[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(content)) as zf:
                    names = [n for n in zf.namelist() if n.lower().endswith((".tif", ".tiff"))]
                    if len(names) != 1:
                        raise RuntimeError(f"Unexpected Earth Engine archive members: {zf.namelist()}")
                    content = zf.read(names[0])
            if content[:2] not in (b"II", b"MM"):
                raise RuntimeError(f"Response was not a TIFF ({response.headers.get('Content-Type')})")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(content)
            tmp.replace(path)
            return path, len(content)
        except Exception as exc:  # retry transient errors; use masked bands if a week has no MOD09GA images
            message = str(exc)
            if (not missing_reflectance and "Band pattern 'red'" in message or
                    not missing_reflectance and "Band pattern 'nir'" in message):
                missing_reflectance = True
                image = weekly_image(start, stop, has_reflectance=False)
                continue
            last = exc
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"{year} {start} tile {x},{y}: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2016)
    ap.add_argument("--end-year", type=int, default=2024)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    ee.Initialize(project=PROJECT)
    jobs = [(y, a, b, x, z) for y in range(args.start_year, args.end_year + 1)
            for a, b in weeks(y) for x, z in TILES]
    total = len(jobs)
    done = 0
    bytes_new = 0
    errors = []
    error_log = OUT / "failed_jobs.jsonl"
    error_log.parent.mkdir(parents=True, exist_ok=True)
    error_log.write_text("", encoding="utf-8")
    print(f"Submitting {total} resumable weekly tile downloads to {OUT}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_one, *job) for job in jobs]
        for future in as_completed(futures):
            try:
                _, n = future.result()
                bytes_new += n
            except Exception as exc:
                message = str(exc)
                errors.append(message)
                with error_log.open("a", encoding="utf-8") as log:
                    log.write(json.dumps({"error": message}, ensure_ascii=False) + "\n")
            done += 1
            if done % 25 == 0 or done == total:
                print(f"{done}/{total}; newly downloaded {bytes_new/1e6:.1f} MB; failures {len(errors)}", flush=True)
    manifest = {"project": PROJECT, "collections": [LAI_COLLECTION, REFL_COLLECTION],
                "weekly_bins": "Jan 1 anchored, 7 days (last may be shorter)",
                "projection": "MODIS sinusoidal SR-ORG:6974; native 463.3127 m grid",
                "tiles_lonlat_2p5deg": TILES, "years": [args.start_year, args.end_year],
                "completed_jobs": total-len(errors), "failed_jobs": errors}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Finished with {len(errors)} failures; see {OUT / 'download_manifest.json'}", flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

