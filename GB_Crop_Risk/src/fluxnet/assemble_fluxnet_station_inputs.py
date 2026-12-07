"""Assemble monthly GEE station tables into training-compatible NetCDF files."""
from __future__ import annotations

import argparse
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

from submit_fluxnet_station_gee_exports import ERA5_BANDS


ERA5_UNITS = {
    "dewpoint_temperature_2m": "K", "temperature_2m": "K", "soil_temperature_level_1": "K",
    "snow_cover": "%", "volumetric_soil_water_layer_1": "Volume fraction", "forecast_albedo": "",
    "surface_latent_heat_flux_sum": "J/m^2", "surface_sensible_heat_flux_sum": "J/m^2",
    "surface_solar_radiation_downwards_sum": "J/m^2", "surface_thermal_radiation_downwards_sum": "J/m^2",
    "evaporation_from_the_top_of_canopy_sum": "m of water equivalent", "surface_pressure": "Pa",
    "total_precipitation_sum": "m", "temperature_2m_min": "K", "temperature_2m_max": "K",
    "u_component_of_wind_10m": "m/s", "v_component_of_wind_10m": "m/s",
    "surface_net_solar_radiation_sum": "J/m^2", "surface_net_thermal_radiation_sum": "J/m^2",
}


def create_file(path: Path, meta: pd.DataFrame, dates: pd.DatetimeIndex, variables: dict[str, str], source: str):
    ds = nc.Dataset(path, "w", format="NETCDF4")
    ds.createDimension("ID", len(meta))
    ds.createDimension("time", len(dates))
    vid = ds.createVariable("ID", str, ("ID",)); vid[:] = meta.ID.astype(str).to_numpy()
    lat = ds.createVariable("latitude", "f8", ("ID",)); lat[:] = meta.latitude; lat.units = "degrees_north"
    lon = ds.createVariable("longitude", "f8", ("ID",)); lon[:] = meta.longitude; lon.units = "degrees_east"
    vt = ds.createVariable("time", "f8", ("time",))
    vt.units = "days since 2000-01-01 00:00:00"; vt.calendar = "standard"
    vt[:] = nc.date2num(dates.to_pydatetime(), vt.units, vt.calendar)
    for name, unit in variables.items():
        var = ds.createVariable(name, "f4", ("ID", "time"), zlib=True, complevel=4,
                                chunksizes=(1, min(366, len(dates))), fill_value=np.float32(-9999))
        var.units = unit
    ds.source = source
    ds.temporal_coverage = f"{dates[0].date()} to {dates[-1].date()}"
    return ds


def fill_product(ds, folder: Path, names: list[str], meta: pd.DataFrame, dates: pd.DatetimeIndex):
    id_order = meta.ID.astype(str).tolist()
    for file in sorted(folder.glob("*.csv.gz")):
        frame = pd.read_csv(file, compression="gzip")
        if frame.empty:
            continue
        frame["date"] = pd.to_datetime(frame["date"])
        frame = frame.drop_duplicates(["ID", "date"], keep="last")
        month_dates = dates[(dates.year == frame.date.iloc[0].year) & (dates.month == frame.date.iloc[0].month)]
        positions = dates.get_indexer(month_dates)
        for name in names:
            if name not in frame:
                continue
            matrix = frame.pivot(index="ID", columns="date", values=name).reindex(index=id_order, columns=month_dates)
            ds.variables[name][:, positions] = matrix.to_numpy(dtype="float32")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--start-year", type=int, default=2000)
    p.add_argument("--end-year", type=int, default=2025)
    args = p.parse_args()
    source, out = Path(args.input), Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(args.metadata).sort_values("ID").reset_index(drop=True)
    dates = pd.date_range(f"{args.start_year}-01-01", f"{args.end_year}-12-31", freq="D")

    products = [
        ("evi2", {"R": "1", "NIR": "1", "EVI2": "1"}, "MODIS_MCD43A4_daily_EVI2-FLUXNET_Shuttle.nc", "MODIS/061/MCD43A4 daily NBAR, QA-masked"),
        ("lai_fapar", {"LAI": "m2/m2", "FAPAR": "1"}, "MODIS_MCD15A3H_4day_LAI_FAPAR-FLUXNET_Shuttle.nc", "MODIS/061/MCD15A3H four-day composite, QA-masked"),
        ("era5", ERA5_UNITS, "ERA5-Land-daily-FLUXNET_Shuttle.nc", "ECMWF/ERA5_LAND/DAILY_AGGR"),
    ]
    for product, variables, filename, description in products:
        target = out / filename
        temp = target.with_suffix(target.suffix + ".part")
        temp.unlink(missing_ok=True)
        ds = create_file(temp, meta, dates, variables, description)
        try:
            fill_product(ds, source / product, list(variables), meta, dates)
        finally:
            ds.close()
        temp.replace(target)
        print(f"Wrote {target}", flush=True)


if __name__ == "__main__":
    main()
