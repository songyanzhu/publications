"""Create a balanced, spatially stratified GB sample of MODIS-sized pixels.

Sampling frame uses UKCEH 2024 field polygons. Each field centroid is assigned
to the native MODIS sinusoidal 463 m grid; field area is accumulated by crop
class and pixel, then each pixel is assigned to its dominant crop stratum.
The centroid method is for sampling-frame construction only. Final per-pixel
crop fractions must be calculated with polygon-pixel intersections.
"""
from __future__ import annotations
import os

from pathlib import Path
import json

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer

ROOT = Path(os.environ.get("CROP_RISK_ROOT", Path(__file__).resolve().parents[2]))
GPKG = ROOT / "data/raw/ukceh_crops_2016_2024/lccm-2024_6501934/lccm-2024_6501934.gpkg"
OUT_DIR = ROOT / "outputs/gb_crop_lai_decomposition"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUT_DIR / "gb_2400_modis_pixel_stratified_sample.csv"
OUT_COUNTS = OUT_DIR / "gb_modis_sampling_frame_counts.csv"
OUT_META = OUT_DIR / "gb_modis_sampling_frame_metadata.json"

N_SAMPLE = 2400
SEED = 20261022
PIXEL_SIZE = 463.3127165
X_ORIGIN = -20015109.354
Y_ORIGIN = 10007554.677003
SINU = CRS.from_proj4("+proj=sinu +R=6371007.181 +nadgrids=@null +wktext +units=m +no_defs")
TO_SINU = Transformer.from_crs("EPSG:27700", SINU, always_xy=True)
TO_WGS84 = Transformer.from_crs(SINU, "EPSG:4326", always_xy=True)
EXCLUDE = {"Solar panels"}


def broad_region(northing: np.ndarray) -> np.ndarray:
    # Broad north-south strata to avoid drawing the national sample from the
    # densely cropped south/east alone. They are sampling bands, not admin regions.
    return np.select([northing < 250_000, northing < 450_000,
                      northing < 650_000],
                     ["South", "Central", "North"], default="Scotland")


def main() -> None:
    print(f"Reading {GPKG}", flush=True)
    fields = gpd.read_file(GPKG, columns=["crop_name", "geometry"])
    fields = fields.loc[fields.crop_name.notna() & ~fields.crop_name.isin(EXCLUDE)].copy()
    centroids = fields.geometry.centroid
    east = centroids.x.to_numpy()
    north = centroids.y.to_numpy()
    sx, sy = TO_SINU.transform(east, north)
    col = np.floor((np.asarray(sx) - X_ORIGIN) / PIXEL_SIZE).astype(np.int64)
    row = np.floor((Y_ORIGIN - np.asarray(sy)) / PIXEL_SIZE).astype(np.int64)
    regions = broad_region(north)
    area_ha = fields.geometry.area.to_numpy() / 10_000.0
    frame = pd.DataFrame({"row": row, "col": col,
                          "crop_class": fields.crop_name.astype(str).to_numpy(),
                          "region": regions, "field_area_ha_proxy": area_ha})

    # Assign each MODIS pixel to the crop with the largest aggregate field-area
    # proxy, so the final sample contains unique pixels and crop strata.
    by_crop = (frame.groupby(["row", "col", "crop_class", "region"], as_index=False)
               .agg(crop_area_ha_proxy=("field_area_ha_proxy", "sum"),
                    parcel_centroid_count=("field_area_ha_proxy", "size")))
    by_crop = by_crop.sort_values(["row", "col", "crop_area_ha_proxy"],
                                  ascending=[True, True, False])
    pixels = by_crop.drop_duplicates(["row", "col"], keep="first").reset_index(drop=True)
    counts = (pixels.groupby(["crop_class", "region"], as_index=False)
              .agg(candidate_pixels=("row", "size"),
                   median_crop_area_ha_proxy=("crop_area_ha_proxy", "median")))
    counts.to_csv(OUT_COUNTS, index=False)

    rng = np.random.default_rng(SEED)
    classes = sorted(pixels.crop_class.unique())
    if len(classes) * 4 > N_SAMPLE:
        raise RuntimeError("N_SAMPLE too small for at least four samples per crop class")
    base = N_SAMPLE // len(classes)
    extra = N_SAMPLE % len(classes)
    quotas = {crop: base + (i < extra) for i, crop in enumerate(classes)}
    selected = []
    shortages = {}

    for crop in classes:
        group = pixels[pixels.crop_class.eq(crop)]
        target = int(quotas[crop])
        regions_here = sorted(group.region.unique())
        # Equal allocation among the regions where the class occurs.
        region_targets = {r: target // len(regions_here) for r in regions_here}
        for r in regions_here[:target % len(regions_here)]:
            region_targets[r] += 1
        chosen = []
        for region, n in region_targets.items():
            candidates = group[group.region.eq(region)]
            take = min(n, len(candidates))
            if take:
                chosen.append(candidates.sample(n=take, random_state=int(rng.integers(0, 2**31-1))))
        block = pd.concat(chosen, ignore_index=True) if chosen else group.iloc[0:0].copy()
        remaining = target - len(block)
        if remaining > 0:
            rest = group.loc[~group.set_index(["row", "col"]).index.isin(
                block.set_index(["row", "col"]).index)]
            take = min(remaining, len(rest))
            if take:
                block = pd.concat([block, rest.sample(n=take,
                    random_state=int(rng.integers(0, 2**31-1)))], ignore_index=True)
        if len(block) < target:
            shortages[crop] = target - len(block)
        selected.append(block)

    sample = pd.concat(selected, ignore_index=True).drop_duplicates(["row", "col"])
    # If duplicate pixels crossed class assignment due tied categories, refill
    # from the national unselected frame using largest remaining class deficits.
    remaining = N_SAMPLE - len(sample)
    if remaining > 0:
        pool = pixels.loc[~pixels.set_index(["row", "col"]).index.isin(
            sample.set_index(["row", "col"]).index)]
        refill = pool.sample(n=min(remaining, len(pool)), random_state=SEED)
        sample = pd.concat([sample, refill], ignore_index=True)
    sample = sample.drop_duplicates(["row", "col"]).reset_index(drop=True)
    sample["sample_id"] = [f"GBMODIS_{i:04d}" for i in range(1, len(sample)+1)]
    sample["pixel_center_x_sinu_m"] = X_ORIGIN + (sample.col.to_numpy() + 0.5) * PIXEL_SIZE
    sample["pixel_center_y_sinu_m"] = Y_ORIGIN - (sample.row.to_numpy() + 0.5) * PIXEL_SIZE
    lon, lat = TO_WGS84.transform(sample.pixel_center_x_sinu_m.to_numpy(),
                                  sample.pixel_center_y_sinu_m.to_numpy())
    sample["lon"] = lon
    sample["lat"] = lat
    sample["target_crop_quota"] = sample.crop_class.map(quotas)
    sample["sampling_seed"] = SEED
    sample["frame_method"] = "UKCEH 2024 field centroids assigned to 463m sinusoidal pixels; dominant crop by summed parcel area"
    sample.to_csv(OUT_CSV, index=False)

    meta = {"target_sample_n": N_SAMPLE, "actual_n": int(len(sample)), "seed": SEED,
            "n_crop_classes": len(classes), "classes": classes,
            "balanced_quota_per_class": quotas,
            "shortages": shortages,
            "unique_candidate_pixels": int(len(pixels)),
            "frame_method": "For frame construction only, each UKCEH field centroid is assigned to native 463.3127m MODIS sinusoidal grid; field areas are summed by crop/pixel; each unique pixel is assigned to its largest crop-area proxy.",
            "warning": "Not final crop fractions: exact selected-pixel fractions must be computed with field-pixel area intersections. Exclude Solar panels; Other crops is an aggregate class.",
            "files": [OUT_CSV.name, OUT_COUNTS.name]}
    OUT_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Fields={len(fields):,}; unique candidate pixels={len(pixels):,}; crop classes={len(classes)}", flush=True)
    print(f"Saved {len(sample)} unique MODIS-sized pixels to {OUT_CSV}", flush=True)
    print("Candidates per dominant crop class:")
    print(pixels.groupby("crop_class").size().sort_values(ascending=False).to_string())
    print("Selected sample per dominant crop class:")
    print(sample.groupby("crop_class").size().to_string())
    print("Selected sample per crop × broad north-south band:")
    print(sample.groupby(["crop_class", "region"]).size().to_string())


if __name__ == "__main__":
    main()
