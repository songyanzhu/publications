"""Add explicitly labelled DT/NT flux partitions and NEE uncertainty columns.

Streams one station at a time, writes a temporary gzip CSV, then replaces the
merged daily file only after a complete successful pass.
"""
from __future__ import annotations

import gzip
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CROP_RISK_ROOT", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data/raw/fluxnet_shuttle/FLUXMET_DD"
OUT = ROOT / "outputs/fluxnet_smartforest4d/fluxnet_shuttle_daily_merged.csv.gz"
TMP = OUT.with_name(OUT.name + ".tmp")
ROWS_PER_SITE = 9497  # existing daily table contains 2000-01-01 through 2025-12-31 per station
FLUX_COLUMNS = {
    "GPP_DT": "GPP_DT_VUT_REF",
    "GPP_NT": "GPP_NT_VUT_REF",
    "Reco_DT": "RECO_DT_VUT_REF",
    "Reco_NT": "RECO_NT_VUT_REF",
    "NEE_RANDUNC": "NEE_VUT_REF_RANDUNC",
    "NEE_JOINTUNC": "NEE_VUT_REF_JOINTUNC",
}


def clean(s: pd.Series, nonnegative=False) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce").replace(-9999.0, np.nan)
    x = x.where(np.isfinite(x))
    if nonnegative:
        x = x.where(x >= 0)
    return x


def main():
    manifest = pd.read_csv(RAW / "download_manifest.csv")
    site_to_file = {
        str(r.site_id): Path(str(r.file))
        for r in manifest.itertuples(index=False)
        if pd.notna(r.site_id) and pd.notna(r.file) and Path(str(r.file)).exists()
    }
    written, missing_source_columns = 0, {}
    counts = {name: 0 for name in ["GPP_DT", "GPP_NT", "Reco_DT", "Reco_NT", "NEE_RANDUNC", "NEE_JOINTUNC"]}
    expected = ["ID", "time", "IGBP", "IGBP_code", "latitude", "longitude", "KOPPEN_code",
                "El-Nino-La-Nina", "DEM_m", "EVI2", "LAI", "FAPAR", "temperature_2m_C",
                "temperature_2m_min_C", "temperature_2m_max_C", "dewpoint_temperature_2m_C",
                "soil_temperature_level_1_C", "VPD_hPa", "precipitation_mm_day", "shortwave_radiation_W_m2",
                "net_shortwave_radiation_W_m2", "net_thermal_radiation_W_m2", "soil_moisture_m3_m3",
                "wind_speed_m_s", "snow_cover_percent", "year", "doy_sin", "doy_cos",
                *FLUX_COLUMNS.keys(), "NEE"]

    try:
        with gzip.open(TMP, "wt", encoding="utf-8", newline="") as fout:
            for chunk in pd.read_csv(OUT, chunksize=ROWS_PER_SITE):
                if chunk.ID.nunique() != 1 or len(chunk) != ROWS_PER_SITE:
                    raise ValueError(f"Expected one complete station block ({ROWS_PER_SITE} rows), got {chunk.ID.nunique()} IDs/{len(chunk)} rows")
                site = str(chunk.ID.iloc[0])
                fpath = site_to_file.get(site)
                if fpath is None:
                    raise FileNotFoundError(f"No FLUXMET_DD source for {site}")
                present = set(pd.read_csv(fpath, nrows=0).columns)
                wanted = ["TIMESTAMP", *FLUX_COLUMNS.values(), "NEE_VUT_REF"]
                usecols = [c for c in wanted if c in present]
                raw = pd.read_csv(fpath, usecols=usecols, low_memory=False)
                if "TIMESTAMP" not in raw:
                    raise ValueError(f"No TIMESTAMP in {fpath}")
                raw["time"] = pd.to_datetime(raw.TIMESTAMP.astype(str), format="%Y%m%d", errors="coerce")
                raw = raw.dropna(subset=["time"]).drop_duplicates("time", keep="last").set_index("time")
                dates = pd.to_datetime(chunk.time)

                # Replace the ambiguous old columns with explicitly named daytime products.
                chunk = chunk.rename(columns={"GPP": "GPP_DT", "Reco": "Reco_DT"})
                source_map = {**FLUX_COLUMNS, "NEE": "NEE_VUT_REF"}
                for out_name, source_name in source_map.items():
                    if source_name in raw:
                        values = clean(raw[source_name], nonnegative=(out_name.startswith("GPP") or out_name.startswith("Reco") or "UNC" in out_name))
                        chunk[out_name] = values.reindex(dates).to_numpy()
                    else:
                        chunk[out_name] = np.nan
                        missing_source_columns.setdefault(source_name, 0)
                        missing_source_columns[source_name] += 1
                chunk = chunk[expected]
                chunk.to_csv(fout, index=False, header=(written == 0), date_format="%Y-%m-%d")
                written += 1
                for name in counts:
                    counts[name] += int(chunk[name].notna().sum())
                if written % 50 == 0:
                    print(f"updated {written} sites", flush=True)
        os.replace(TMP, OUT)
    except Exception:
        if TMP.exists():
            TMP.unlink()
        raise

    print({"sites_updated": written, "nonmissing_flux_counts": counts,
           "source_columns_missing_by_site": missing_source_columns, "output": str(OUT)})


if __name__ == "__main__":
    main()
