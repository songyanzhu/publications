"""Submit yearly, batched GEE exports for all FLUXNET Shuttle station locations."""
from __future__ import annotations
import os

import argparse
import json
from pathlib import Path

import ee
import pandas as pd


ERA5_BANDS = [
    "dewpoint_temperature_2m", "temperature_2m", "soil_temperature_level_1",
    "snow_cover", "volumetric_soil_water_layer_1", "forecast_albedo",
    "surface_latent_heat_flux_sum", "surface_sensible_heat_flux_sum",
    "surface_solar_radiation_downwards_sum", "surface_thermal_radiation_downwards_sum",
    "evaporation_from_the_top_of_canopy_sum", "surface_pressure",
    "total_precipitation_sum", "temperature_2m_min", "temperature_2m_max",
    "u_component_of_wind_10m", "v_component_of_wind_10m",
    "surface_net_solar_radiation_sum", "surface_net_thermal_radiation_sum",
]


def feature_collection(frame: pd.DataFrame) -> ee.FeatureCollection:
    return ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([float(r.longitude), float(r.latitude)]), {"ID": str(r.ID)})
        for r in frame.itertuples(index=False)
    ])


def dated_samples(image: ee.Image, sites: ee.FeatureCollection, scale: int, bands: list[str]):
    date = image.date().format("YYYY-MM-dd")
    return image.select(bands).sampleRegions(
        collection=sites, properties=["ID"], scale=scale, geometries=False, tileScale=4
    ).map(lambda f: f.set("date", date))


def evi_image(image: ee.Image) -> ee.Image:
    red = image.select("Nadir_Reflectance_Band1").multiply(0.0001).rename("R")
    nir = image.select("Nadir_Reflectance_Band2").multiply(0.0001).rename("NIR")
    q1 = image.select("BRDF_Albedo_Band_Mandatory_Quality_Band1").lte(1)
    q2 = image.select("BRDF_Albedo_Band_Mandatory_Quality_Band2").lte(1)
    evi2 = nir.subtract(red).multiply(2.5).divide(nir.add(red.multiply(2.4)).add(1)).rename("EVI2")
    return red.addBands([nir, evi2]).updateMask(q1.And(q2)).copyProperties(image, ["system:time_start"])


def lai_image(image: ee.Image) -> ee.Image:
    qc = image.select("FparLai_QC")
    good = qc.bitwiseAnd(1).eq(0).And(qc.rightShift(5).bitwiseAnd(7).lte(1))
    lai = image.select("Lai").multiply(0.1).rename("LAI")
    fapar = image.select("Fpar").multiply(0.01).rename("FAPAR")
    return lai.addBands(fapar).updateMask(good).copyProperties(image, ["system:time_start"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--project", default=os.environ.get("EE_PROJECT"))
    p.add_argument("--drive-folder", default="fluxnet_shuttle_station_inputs")
    p.add_argument("--start-year", type=int, default=2000)
    p.add_argument("--end-year", type=int, default=2025)
    p.add_argument("--products", nargs="+", choices=["evi2", "lai_fapar", "era5"], default=["evi2", "lai_fapar", "era5"])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    ee.Initialize(project=args.project)
    meta = pd.read_csv(args.metadata)
    sites = feature_collection(meta)
    manifest_path = Path(args.manifest)
    previous = []
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
    keys = {(x["product"], x["year"]) for x in previous}

    entries = list(previous)
    for year in range(args.start_year, args.end_year + 1):
        start, end = ee.Date.fromYMD(year, 1, 1), ee.Date.fromYMD(year + 1, 1, 1)
        specs = []
        if "evi2" in args.products:
            coll = ee.ImageCollection("MODIS/061/MCD43A4").filterDate(start, end).map(evi_image)
            rows = coll.map(lambda im: dated_samples(im, sites, 500, ["R", "NIR", "EVI2"])).flatten()
            specs.append(("evi2", rows, ["ID", "date", "R", "NIR", "EVI2"]))
        if "lai_fapar" in args.products:
            coll = ee.ImageCollection("MODIS/061/MCD15A3H").filterDate(start, end).map(lai_image)
            rows = coll.map(lambda im: dated_samples(im, sites, 500, ["LAI", "FAPAR"])).flatten()
            specs.append(("lai_fapar", rows, ["ID", "date", "LAI", "FAPAR"]))
        if "era5" in args.products:
            coll = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").filterDate(start, end).select(ERA5_BANDS)
            rows = coll.map(lambda im: dated_samples(im, sites, 11132, ERA5_BANDS)).flatten()
            specs.append(("era5", rows, ["ID", "date", *ERA5_BANDS]))

        for product, rows, selectors in specs:
            if (product, year) in keys:
                continue
            prefix = f"fluxnet_shuttle_{product}_{year}"
            if args.dry_run:
                print("DRY", prefix)
                continue
            task = ee.batch.Export.table.toDrive(
                collection=rows, description=prefix, folder=args.drive_folder,
                fileNamePrefix=prefix, fileFormat="CSV", selectors=selectors,
            )
            task.start()
            entry = {"product": product, "year": year, "task_id": task.id, "prefix": prefix}
            entries.append(entry)
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
            print("SUBMITTED", entry)


if __name__ == "__main__":
    main()
