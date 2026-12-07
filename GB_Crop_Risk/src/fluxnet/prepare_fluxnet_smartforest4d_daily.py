"""Build a daily FLUXNET Shuttle + satellite + ERA5-Land table.

Output rows are indexed by (ID, time) when read into pandas. MODIS MCD15A3H
4-day LAI/FAPAR composites are carried forward only across their four-day
composite period; gaps are left missing. ERA5-Land and FLUXMET_DD are daily.
"""
from __future__ import annotations
import os

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(os.environ.get("CROP_RISK_ROOT", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data/raw/fluxnet_shuttle"
PRODUCTS = ROOT / "data/processed/fluxnet_shuttle/station_inputs"
OUTDIR = ROOT / "outputs/fluxnet_smartforest4d"
OUTDIR.mkdir(parents=True, exist_ok=True)
OUT = OUTDIR / "fluxnet_shuttle_daily_merged.csv.gz"
META_OUT = OUTDIR / "daily_merge_metadata.json"
FILL = -9999.0

TARGETS = {
    "GPP_DT": "GPP_DT_VUT_REF",
    "GPP_NT": "GPP_NT_VUT_REF",
    "Reco_DT": "RECO_DT_VUT_REF",
    "Reco_NT": "RECO_NT_VUT_REF",
    "NEE": "NEE_VUT_REF",
    "NEE_RANDUNC": "NEE_VUT_REF_RANDUNC",
    "NEE_JOINTUNC": "NEE_VUT_REF_JOINTUNC",
}

# MODIS MCD12Q1 IGBP land-cover class codes.
IGBP_CODE = {
    "ENF": 1, "EBF": 2, "DNF": 3, "DBF": 4, "MF": 5,
    "CSH": 6, "OSH": 7, "WSA": 8, "SAV": 9, "GRA": 10,
    "WET": 11, "CRO": 12, "URB": 13, "CVM": 14,
    "SNO": 15, "BSV": 16, "WAT": 17,
}

# Same annual ENSO class map as geoxai/geo/climate.py:get_ONI().
ENSO_BY_YEAR = {
    2000: -1, 2001: 0, 2002: 2, 2003: 0, 2004: 1, 2005: -1,
    2006: 1, 2007: -3, 2008: -1, 2009: 2, 2010: -3, 2011: -2,
    2012: 0, 2013: 0, 2014: 1, 2015: 4, 2016: -1, 2017: -1,
    2018: 1, 2019: 0, 2020: -2, 2021: -2, 2022: -2, 2023: 3,
    2024: -1, 2025: 0,
}


def clean(values):
    a = np.asarray(values, dtype="float64").copy()
    a[(~np.isfinite(a)) | (a <= -9000)] = np.nan
    return a


def esat_hpa(temp_c):
    return 6.112 * np.exp(17.67 * temp_c / (temp_c + 243.5))


def main():
    meta = pd.read_csv(RAW / "FLUXMET_DD/catalog_snapshot_used.csv")
    meta = meta.rename(columns={"site_id": "ID", "location_lat": "latitude", "location_long": "longitude"})
    meta["ID"] = meta.ID.astype(str)
    meta = meta.drop_duplicates("ID").set_index("ID")
    dem = pd.read_csv(PRODUCTS / "DEM_tower-FLUXNET_Shuttle.csv").set_index("ID")["DEM"]
    koppen = pd.read_csv(PRODUCTS / "KOPPEN_tower-FLUXNET_Shuttle.csv").set_index("ID")["KOPPEN"]

    evi_ds = xr.open_dataset(PRODUCTS / "MODIS_MCD43A4_daily_EVI2-FLUXNET_Shuttle.nc")
    lai_ds = xr.open_dataset(PRODUCTS / "MODIS_MCD15A3H_4day_LAI_FAPAR-FLUXNET_Shuttle.nc")
    era_ds = xr.open_dataset(PRODUCTS / "ERA5-Land-daily-FLUXNET_Shuttle.nc")
    dates = pd.DatetimeIndex(evi_ds.time.values).normalize()
    lai_dates = pd.DatetimeIndex(lai_ds.time.values).normalize()
    era_dates = pd.DatetimeIndex(era_ds.time.values).normalize()

    manifest = pd.read_csv(RAW / "FLUXMET_DD/download_manifest.csv")
    site_to_file = {
        str(r.site_id): Path(str(r.file))
        for r in manifest.itertuples(index=False)
        if pd.notna(r.site_id) and pd.notna(r.file) and Path(str(r.file)).exists()
    }
    output_columns = [
        "ID", "time", "IGBP", "IGBP_code", "latitude", "longitude", "KOPPEN_code",
        "El-Nino-La-Nina", "DEM_m", "EVI2", "LAI", "FAPAR",
        "temperature_2m_C", "temperature_2m_min_C", "temperature_2m_max_C",
        "dewpoint_temperature_2m_C", "soil_temperature_level_1_C", "VPD_hPa",
        "precipitation_mm_day", "shortwave_radiation_W_m2",
        "net_shortwave_radiation_W_m2", "net_thermal_radiation_W_m2",
        "soil_moisture_m3_m3", "wind_speed_m_s", "snow_cover_percent",
        "year", "doy_sin", "doy_cos", *TARGETS.keys(),
    ]
    counts = {"sites_written": 0, "rows_written": 0, "sites_without_flux_or_satellite": [], "errors": []}

    # Stream station chunks to avoid holding the multi-million-row table in RAM.
    with gzip.open(OUT, "wt", encoding="utf-8", newline="") as fout:
        for n, (site, row) in enumerate(meta.iterrows(), start=1):
            flux_path = site_to_file.get(site)
            ids = evi_ds.ID.values.astype(str)
            if flux_path is None or site not in ids:
                counts["sites_without_flux_or_satellite"].append(site)
                continue
            try:
                usecols = ["TIMESTAMP", *TARGETS.values()]
                raw = pd.read_csv(flux_path, usecols=lambda c: c in usecols, low_memory=False)
                if "TIMESTAMP" not in raw:
                    counts["sites_without_flux_or_satellite"].append(site)
                    continue
                raw["time"] = pd.to_datetime(raw["TIMESTAMP"].astype(str), format="%Y%m%d", errors="coerce")
                raw = raw.dropna(subset=["time"]).set_index("time").sort_index()
                daily = pd.DataFrame(index=dates)

                for target, source in TARGETS.items():
                    if source not in raw:
                        daily[target] = np.nan
                    else:
                        vals = pd.to_numeric(raw[source], errors="coerce").replace(FILL, np.nan)
                        if target.startswith(("GPP", "Reco")) or "UNC" in target:
                            vals = vals.where(vals >= 0)
                        daily[target] = vals.reindex(dates).to_numpy()

                ei = int(np.flatnonzero(ids == site)[0])
                li = int(np.flatnonzero(lai_ds.ID.values.astype(str) == site)[0])
                ri = int(np.flatnonzero(era_ds.ID.values.astype(str) == site)[0])
                evi = clean(evi_ds["EVI2"].isel(ID=ei).values)
                evi[(evi < -1) | (evi > 1.5)] = np.nan
                daily["EVI2"] = pd.Series(evi, index=dates).reindex(dates).to_numpy()

                # MCD15A3H composites represent four-day periods. Repeat each valid
                # composite over those four days only, without interpolation across gaps.
                for var, upper in (("LAI", 8.0), ("FAPAR", 1.0)):
                    vals = clean(lai_ds[var].isel(ID=li).values)
                    vals[(vals < 0) | (vals > upper)] = np.nan
                    s = pd.Series(vals, index=lai_dates).reindex(dates)
                    daily[var] = s.ffill(limit=3).to_numpy()

                def get_era(name):
                    return pd.Series(clean(era_ds[name].isel(ID=ri).values), index=era_dates).reindex(dates).to_numpy()

                temp = get_era("temperature_2m") - 273.15
                dew = get_era("dewpoint_temperature_2m") - 273.15
                daily["temperature_2m_C"] = temp
                daily["temperature_2m_min_C"] = get_era("temperature_2m_min") - 273.15
                daily["temperature_2m_max_C"] = get_era("temperature_2m_max") - 273.15
                daily["dewpoint_temperature_2m_C"] = dew
                daily["soil_temperature_level_1_C"] = get_era("soil_temperature_level_1") - 273.15
                daily["VPD_hPa"] = np.maximum(esat_hpa(temp) - esat_hpa(dew), 0)
                daily["precipitation_mm_day"] = get_era("total_precipitation_sum") * 1000.0
                daily["shortwave_radiation_W_m2"] = get_era("surface_solar_radiation_downwards_sum") / 86400.0
                daily["net_shortwave_radiation_W_m2"] = get_era("surface_net_solar_radiation_sum") / 86400.0
                daily["net_thermal_radiation_W_m2"] = get_era("surface_net_thermal_radiation_sum") / 86400.0
                daily["soil_moisture_m3_m3"] = get_era("volumetric_soil_water_layer_1")
                u, v = get_era("u_component_of_wind_10m"), get_era("v_component_of_wind_10m")
                daily["wind_speed_m_s"] = np.sqrt(u * u + v * v)
                daily["snow_cover_percent"] = get_era("snow_cover")

                igbp = str(row.igbp)
                kop = pd.to_numeric(pd.Series([koppen.get(site, np.nan)]), errors="coerce").iloc[0]
                lat, lon = float(row.latitude), float(row.longitude)
                year = dates.year
                doy = dates.dayofyear.to_numpy()
                daily["ID"] = site
                daily["time"] = dates
                daily["IGBP"] = igbp
                daily["IGBP_code"] = IGBP_CODE.get(igbp, np.nan)
                daily["latitude"], daily["longitude"] = lat, lon
                daily["KOPPEN_code"] = kop
                daily["El-Nino-La-Nina"] = pd.Series(year, index=dates).map(ENSO_BY_YEAR).to_numpy()
                daily["DEM_m"] = pd.to_numeric(dem.get(site, np.nan), errors="coerce")
                daily["year"] = year
                daily["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
                daily["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
                daily = daily[output_columns]
                daily.to_csv(fout, index=False, header=(counts["sites_written"] == 0), date_format="%Y-%m-%d")
                counts["sites_written"] += 1
                counts["rows_written"] += len(daily)
            except Exception as exc:
                counts["errors"].append({"ID": site, "error": repr(exc)})
                print(f"site failed {site}: {exc}", flush=True)
            if n % 50 == 0:
                print(f"processed {n}/{len(meta)} sites; wrote {counts['rows_written']:,} rows", flush=True)

    summary = {
        **counts,
        "output": str(OUT),
        "date_start": str(dates.min().date()),
        "date_end": str(dates.max().date()),
        "index_when_loaded": ["ID", "time"],
        "IGBP_code_scheme": "MODIS MCD12Q1 IGBP classes 1-17; crosswalk from FLUXNET IGBP labels",
        "DEM_source": str(PRODUCTS / "DEM_tower-FLUXNET_Shuttle.csv"),
        "ENSO_source": "geoxai/geo/climate.py:get_ONI annual classes, joined by calendar year",
        "LAI_FAPAR_temporal_handling": "MCD15A3H valid 4-day composite values carried forward at most 3 days; missing periods remain missing",
        "units": {
            "GPP_DT": "g C m-2 d-1; daytime partitioning (FLUXMET_DD)",
            "GPP_NT": "g C m-2 d-1; nighttime partitioning (FLUXMET_DD)",
            "Reco_DT": "g C m-2 d-1; daytime partitioning (FLUXMET_DD)",
            "Reco_NT": "g C m-2 d-1; nighttime partitioning (FLUXMET_DD)",
            "NEE": "g C m-2 d-1; VUT reference NEE (FLUXMET_DD)",
            "NEE_RANDUNC": "g C m-2 d-1; random uncertainty of NEE_VUT_REF",
            "NEE_JOINTUNC": "g C m-2 d-1; joint uncertainty of NEE_VUT_REF",
            "temperature": "degC", "VPD_hPa": "hPa", "precipitation_mm_day": "mm/day",
            "radiation": "W/m2 daily mean", "DEM_m": "m", "soil_moisture_m3_m3": "m3/m3",
        },
    }
    META_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    for ds in (evi_ds, lai_ds, era_ds):
        ds.close()


if __name__ == "__main__":
    main()
