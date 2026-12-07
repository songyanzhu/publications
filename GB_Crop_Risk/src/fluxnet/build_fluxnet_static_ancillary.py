"""Sample the project Köppen and elevation rasters at FLUXNET Shuttle sites."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


def sample_raster(path: Path, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    with rasterio.open(path) as src:
        if src.crs is None or src.crs.to_epsg() != 4326:
            raise ValueError(f"Expected EPSG:4326 raster, got {src.crs}: {path}")
        nodata = src.nodata
        values = np.asarray([v[0] for v in src.sample(zip(lon, lat))], dtype="float64")
        if nodata is not None:
            values[np.isclose(values, nodata)] = np.nan
        return values


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", required=True)
    p.add_argument("--koppen", required=True)
    p.add_argument("--dem", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.catalog).drop_duplicates("site_id").copy()
    meta = meta.rename(columns={"site_id": "ID", "location_lat": "latitude", "location_long": "longitude"})
    meta["latitude"] = pd.to_numeric(meta["latitude"], errors="coerce")
    meta["longitude"] = pd.to_numeric(meta["longitude"], errors="coerce")
    meta = meta.dropna(subset=["ID", "latitude", "longitude"]).sort_values("ID")

    lon = meta["longitude"].to_numpy()
    lat = meta["latitude"].to_numpy()
    # Nearest-neighbour sampling is required for categorical Köppen classes.
    koppen = sample_raster(Path(args.koppen), lon, lat)
    dem = sample_raster(Path(args.dem), lon, lat)
    pd.DataFrame({"ID": meta["ID"], "KOPPEN": koppen}).to_csv(
        out / "KOPPEN_tower-FLUXNET_Shuttle.csv", index=False
    )
    pd.DataFrame({"ID": meta["ID"], "DEM": dem}).to_csv(
        out / "DEM_tower-FLUXNET_Shuttle.csv", index=False
    )
    meta.to_csv(out / "site_metadata-FLUXNET_Shuttle.csv", index=False)
    print(f"Wrote {len(meta)} sites to {out}")


if __name__ == "__main__":
    main()
