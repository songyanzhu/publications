# GB crop risk: drought and heat stress tests with a flux-trained GPP model

Code for the manuscript **"Stress-testing Great Britain's arable yields against drought and heat with a flux-trained productivity model"** (Songyan Zhu, Wenquan Dong, Jian Xu, Han Lin, Panxing He and Jun Ma).

The study drives a flux-trained gross primary productivity (GPP) model with satellite-derived, crop-associated greenness and meteorological data over Great Britain. It links growing-season GPP with regional yield statistics for five crop groups: wheat, winter barley, spring barley, oats and oilseed rape. It then evaluates designed drought, heatwave and compound scenarios.

The GPP model used here is a separately trained XGBoost model with monotone constraints. It is related to the UFLUX framework but is not a UFLUX product. Scenario results are conditional stress tests. The expected shortfall (ES95) describes the worst 5% of the designed region–year–timing outcomes; it is not the probability of a future event.

## Contents

| Path | What it does |
| --- | --- |
| [`notebooks/vegetation_climate_risk_v6.ipynb`](notebooks/vegetation_climate_risk_v6.ipynb) | Main analysis. It trains the monotone-constrained XGBoost GPP model on FLUXNET daily data and runs the leave-site-out evaluation. It trains the crop EVI2 models, builds the GB inputs and links GPP with yield (leave-one-year-out). It also generates the drought, heatwave and compound scenarios, the channel decomposition and the downside-risk tables. Results are written to `outputs/run_summary/`, `outputs/tables/` and `outputs/figures/`. |
| [`notebooks/GB_crop_research_workflow.ipynb`](notebooks/GB_crop_research_workflow.ipynb) | Earlier exploratory workflow. It reads the GB input grid (`outputs/flux_predictions/gb_app_in_2016_2024.nc`) and the crop GPP predictions, and was used for the first crop-season and yield checks. |
| [`src/fluxnet/`](src/fluxnet/) | Builds the FLUXNET training table `outputs/fluxnet_smartforest4d/fluxnet_shuttle_daily_merged.csv.gz`. The steps are: download FLUXNET Shuttle daily (FLUXMET_DD) files; export station ERA5-Land, MODIS and soil inputs from Google Earth Engine (`submit_*`, `download_*`, `finalize_*`, `assemble_*`, `build_fluxnet_static_ancillary.py`); then merge them (`prepare_fluxnet_smartforest4d_daily.py`, `update_daily_flux_partition_columns.py`). |
| [`src/gb_inputs/`](src/gb_inputs/) | Builds the GB inputs. It downloads daily ERA5-Land and weekly MODIS LAI/FAPAR through Earth Engine. It takes a stratified sample of 2,400 MODIS pixels by crop and extracts seasonal Sentinel-2 LAI/FAPAR for them. It then splits each MODIS pixel by crop using UKCEH crop-map fractions and upscales the result to 0.05° (`build_gb_crop_lai_fapar_upscale.py`). |
| [`src/review_checks/extra_tests_code.py`](src/review_checks/extra_tests_code.py) | Additional checks run inside the main notebook: recomputing cached scenarios, the paired Shapley decomposition of the direct and canopy pathways, and the comparison with the original decomposition. It uses objects defined in the notebook. |

## Data

Archived data ([Zenodo, DOI: 10.5281/zenodo.24921845](https://doi.org/10.5281/zenodo.24921845)) contain:
- the FLUXNET-based training table;
- the trained GPP model;
- the official regional yield table;
- the scenario outputs aggregated to region × year × crop;
- the summary tables behind the manuscript figures and tables;
- the outputs of the review checks.

They are organised so that the notebook's `ROOT` folder can be rebuilt as follows:

```
ROOT/
├── outputs/fluxnet_smartforest4d/fluxnet_shuttle_daily_merged.csv.gz   # Zenodo: inputs/
├── outputs/ukceh_crop_yield/ukceh_crop_annual_region_yield_production.csv   # Zenodo: inputs/
├── 1_Models/FLUXNET_shuttle-daily-GPP-XGBmono-v6.joblib            # Zenodo: models/
└── outputs/counterfactual_gb/gpp_hi/ ...                            # Zenodo: results/scenarios/
```

**Not redistributed.** The UKCEH Land Cover® plus: Crops maps (2016–2024) and everything derived from them at pixel or grid level cannot be redistributed under the UKCEH/Digimap licence. This covers the crop area fractions, the crop-decomposed LAI/FAPAR/EVI2 grids (`gb_app_in_2016_2024.nc`, `gb_app_crops_flux_predictions_2016_2024.nc`, `outputs/gb_crop_lai_decomposition/`) and the crop EVI2 models trained on them. Users with their own licence can rebuild these with `src/gb_inputs/` and the notebooks. Regional boundaries come from Defra (England regions 2022) and ONS (UK countries 2022, BGC) under the Open Government Licence.

## Setup

Python 3.10 or later. Install the dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install git+https://github.com/songyanzhu/geoxai.git
```

Set the project root and, for the Earth Engine scripts, your own Earth Engine project:

```bash
export CROP_RISK_ROOT=/path/to/project      # folder holding data/, outputs/, 1_Models/, models/
export EE_PROJECT=your-earth-engine-project
```

Run the scripts in `src/` from the project root (`python src/gb_inputs/build_gb_crop_lai_fapar_upscale.py --help`), then open the notebook and run all cells. Scenario generation resumes from completed scenarios if it is interrupted. A GPU is optional: `fit_xgb` uses CUDA when it is available.

## Known gaps

- `src/gb_inputs/extract_s2_seasonal_lai_fapar_2400.py` imports `SNAP_MODELS` and `run_snap_network` from the helper module `download_weekly_sentinel2_potato_tiles.py`, which implements the Sentinel-2 SNAP biophysical processor neural network. The source of that helper is not included.
- The step that aggregates the upscaled crop Parquet files (`outputs/gb_crop_lai_decomposition/modis_crop_upscale_2016_2024/upscaled/`) and MODIS EVI2 into the 0.05° grid `gb_app_in_2016_2024.nc` was run interactively and is not included as a standalone script.
- The notebook also contains exploratory cells, such as MODIS LAI plots by crop, that are not needed for the manuscript results.

## Citation

Please cite the manuscript (citation to be added on publication) and the original data sources: FLUXNET (Pastorello et al., 2020), ERA5-Land (Muñoz-Sabater et al., 2021), MODIS LAI/FAPAR and EVI2 inputs, Sentinel-2, UKCEH Land Cover® plus: Crops, Defra cereal and oilseed statistics, and the Scottish Government cereal and oilseed harvest estimates.
