# ============================================================
# Extra tests: cells actually run in the notebook (in order; appended to the end of the v6 notebook and dependent on objects defined there)
#   ENGINE, BASE_PRED, predict_crop, build_X, aggregate, make_scenario, add_water_features_weekly,
#   flat, DYN_VARS, CLIM_BASE, intensities, scenario_info_v6, PARTS_DIR, hi_out_dir, gpp_model,
#   EVI2_crop_models, X_names, X_names_EVI, keys, crop_names, official_area, wmean, CROP_ORDER, CROP_LABEL, ROOT
# ============================================================

# %% [markdown]
# # Extra tests
# 
# Additional checks, run in order:
# 1. **Scenario cache check**: recompute a sample of 6 scenarios in a new folder and compare them row by row with the existing cache.
# 2. **Paired channel decomposition** (also fixing the January–March truncation): recompute all 108 scenarios in a new folder, re-predicting the whole year.
#    - Four GPP sets per scenario: B baseline, F full chain, D direct pathway only (EVI2 fixed at the model baseline), C canopy pathway only (weather fixed at baseline);
#    - a symmetric (Shapley) decomposition gives the contributions of the direct and canopy pathways;
#    - a version record (manifest) is saved.
# 3. Summarise the decomposition and compare it with the original results: changes in channel shares, and the effect of the January–March truncation on the full chain.

# %% Extra test 1 — scenario cache check
# ============================================================
# Extra test 1: were the scenario caches produced by the current model?
#   Take 6 scenarios (3 types × weak, strong), recompute them with the original workflow in a new folder, and compare row by row with the cache in PARTS_DIR
#   Reads the old cache only; no existing file is changed
# ============================================================
import time
import hashlib

CHECK_DIR = hi_out_dir / "cache_check"
CHECK_DIR.mkdir(parents=True, exist_ok=True)

# Creation time of the cache files
_mt = pd.Series({p.name: pd.Timestamp(p.stat().st_mtime, unit="s") for p in PARTS_DIR.glob("*.csv")})
print(f"{len(_mt)} cache files, created {_mt.min():%Y-%m-%d %H:%M} — {_mt.max():%Y-%m-%d %H:%M}")

check_rows = (scenario_info_v6.groupby(["type", "intensity"]).head(1)
              .query("intensity in ['weak', 'strong']").reset_index(drop=True))
print("Scenarios checked:", list(check_rows["scenario"]))

res_check = []
for _, row in check_rows.iterrows():
    t0 = time.time()
    cf = make_scenario(CLIM_BASE, scenario_type=row["type"], params=intensities[row["intensity"]],
                       drought_start=int(row["ds"]), drought_duration=int(row["dd"]),
                       heat_start=int(row["hs"]), heat_duration=int(row["hd"]))
    cf = add_water_features_weekly(cf)
    dyn = {v: flat(cf, v) for v in DYN_VARS}
    out = []
    for crop in crop_names:                                   # identical to the original workflow (sel_scen: from April)
        sel = ENGINE[crop]["sel_scen"]
        evi_b, gpp_b = BASE_PRED[crop]
        evi_s, gpp_s = predict_crop(crop, dyn, sel=sel)
        evi, gpp = evi_b.copy(), gpp_b.copy()
        evi[sel], gpp[sel] = evi_s, gpp_s
        out.append(aggregate(crop, evi, gpp)[keys + ["GPP_gs", "EVI2_gs"]])
    new = pd.concat(out, ignore_index=True)
    new.to_csv(CHECK_DIR / f"{row['scenario']}.csv", index=False)
    old = pd.read_csv(PARTS_DIR / f"{row['scenario']}.csv")
    m = old[keys + ["GPP_gs", "EVI2_gs"]].merge(new, on=keys, suffixes=("_old", "_new"))
    for v in ["GPP_gs", "EVI2_gs"]:
        dlt = (m[f"{v}_new"] - m[f"{v}_old"]).abs()
        rel = dlt / m[f"{v}_old"].abs().replace(0, np.nan)
        res_check.append({"scenario": row["scenario"], "variable": v, "n": int(dlt.notna().sum()),
                          "max_abs_diff": dlt.max(), "max_rel_diff": rel.max(),
                          "seconds": round(time.time() - t0)})
res_check = pd.DataFrame(res_check)
display(res_check)
ok = (res_check["max_rel_diff"].fillna(0) < 1e-4).all()
print("Conclusion:", "cache consistent with the current model (relative difference < 1e-4)" if ok else "cache inconsistent with the current model → recompute everything (the next cell recomputes in a new folder)")

# %% [markdown]
# ## Paired channel decomposition (all scenarios recomputed, whole year re-predicted)
# 
# | Set | EVI2 | Weather and water |
# |---|---|---|
# | B baseline | model baseline EVI2 | baseline |
# | F full chain | model scenario EVI2 | scenario |
# | D direct pathway only | model baseline EVI2 (fixed) | scenario |
# | C canopy pathway only | model scenario EVI2 | baseline |
# 
# - **Direct contribution** = [(D − B) + (F − C)] / 2; **canopy contribution** = [(C − B) + (F − D)] / 2; their sum equals F − B exactly. All four sets share the same baseline, so they can be read directly as the contributions of the two pathways.
# - **Whole-year re-prediction**: the original workflow recomputed only from April; here every sample is recomputed, so drought water memory carried into January–March of the next year is included.
# - Results go to a new folder `v7_parts_paired/` and are resumable. The folder holds `manifest.json` with the model fingerprints, features, intensity parameters and time; if the model changes the run stops, so results are never mixed with old ones.
# - Expected run time is about 3 times the original scenario loop (per scenario and crop: 1 EVI2 prediction + 3 GPP predictions).

# %% Extra test 2 — paired channel decomposition (v7_parts_paired)
# ============================================================
# Extra test 2: paired channel decomposition (B / F / D / C share the same baseline), whole-year re-prediction, with version record
# ============================================================
import json
import hashlib
import time

PAIRED_DIR = hi_out_dir / "v7_parts_paired"
PAIRED_DIR.mkdir(parents=True, exist_ok=True)


def _model_fingerprint(m):
    """md5 of the XGBoost model (the fingerprint changes when the model content changes)"""
    try:
        raw = m.get_booster().save_raw()
    except AttributeError:
        import pickle
        raw = pickle.dumps(m)
    return hashlib.md5(bytes(raw)).hexdigest()


manifest = {
    "gpp_model_md5": _model_fingerprint(gpp_model),
    "evi2_models_md5": {c: _model_fingerprint(EVI2_crop_models[c]) for c in crop_names},
    "X_names_gpp": list(X_names), "X_names_evi2": list(X_names_EVI),
    "intensities": json.loads(json.dumps(intensities, default=str)),
    "n_scenarios": int(len(scenario_info_v6)), "repredict": "all months",
    "groups": "B=baseline EVI2+baseline met; F=scen EVI2+scen met; D=baseline EVI2+scen met; C=scen EVI2+baseline met",
}
mf = PAIRED_DIR / "manifest.json"
if mf.exists():
    old_mf = json.loads(mf.read_text(encoding="utf-8"))
    same = all(old_mf.get(k) == manifest[k] for k in ["gpp_model_md5", "evi2_models_md5", "X_names_gpp",
                                                       "X_names_evi2", "intensities", "repredict"])
    if not same:
        raise RuntimeError(f"{PAIRED_DIR} already holds results of a different version (different model or parameters). Use another folder name or empty it before running.")
    print("manifest matches; resuming")
else:
    manifest["created"] = pd.Timestamp.now().isoformat(timespec="seconds")
    mf.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("manifest written:", mf)


def gpp_pred(crop, dyn, evi):
    return np.clip(gpp_model.predict(build_X(ENGINE[crop], dyn, X_names, evi=evi)), 0, None).astype(np.float32)


# Baseline (whole year): B equals BASE_PRED and is used directly
done = sum((PAIRED_DIR / f"{s}.csv").exists() for s in scenario_info_v6["scenario"])
print(f"Completed {done}/{len(scenario_info_v6)}")
t_all = time.time()
for _, row in tqdm(scenario_info_v6.iterrows(), total=len(scenario_info_v6), desc="paired decomposition"):
    part = PAIRED_DIR / f"{row['scenario']}.csv"
    if part.exists():
        continue
    cf = make_scenario(CLIM_BASE, scenario_type=row["type"], params=intensities[row["intensity"]],
                       drought_start=int(row["ds"]), drought_duration=int(row["dd"]),
                       heat_start=int(row["hs"]), heat_duration=int(row["hd"]))
    cf = add_water_features_weekly(cf)
    dyn = {v: flat(cf, v) for v in DYN_VARS}
    out = []
    for crop in crop_names:
        eng = ENGINE[crop]
        evi_b, gpp_B = BASE_PRED[crop]
        evi_s = EVI2_crop_models[crop].predict(build_X(eng, dyn, X_names_EVI)).astype(np.float32)
        gpp_F = gpp_pred(crop, dyn, evi_s)            # full chain
        gpp_D = gpp_pred(crop, dyn, evi_b)            # direct pathway only
        gpp_C = gpp_pred(crop, BASE_DYN, evi_s)       # canopy pathway only
        a_B = aggregate(crop, evi_b, gpp_B)[keys + ["GPP_gs", "EVI2_gs"]].rename(
            columns={"GPP_gs": "GPP_B", "EVI2_gs": "EVI2_B"})
        a_F = aggregate(crop, evi_s, gpp_F)[keys + ["GPP_gs", "EVI2_gs"]].rename(
            columns={"GPP_gs": "GPP_F", "EVI2_gs": "EVI2_F"})
        a_D = aggregate(crop, evi_b, gpp_D)[keys + ["GPP_gs"]].rename(columns={"GPP_gs": "GPP_D"})
        a_C = aggregate(crop, evi_s, gpp_C)[keys + ["GPP_gs"]].rename(columns={"GPP_gs": "GPP_C"})
        out.append(a_B.merge(a_F, on=keys).merge(a_D, on=keys).merge(a_C, on=keys))
    d = pd.concat(out, ignore_index=True)
    d.insert(0, "scenario", row["scenario"])
    _tmp = part.with_suffix(".tmp")
    d.to_csv(_tmp, index=False)
    _tmp.replace(part)
print(f"Done in {(time.time() - t_all) / 60:.1f} minutes")

# %% Extra test 3 — summary and old vs new comparison (38_/39_ CSV)
# ============================================================
# Extra test 3: summary of the paired decomposition + comparison with the original results
#   Unit: relative change of region × year × crop GPP from baseline (%, equal to the yield change under the physical conversion)
#   GB: weighted by official area; mean over 12 timings per crop × type × intensity (as in the original channel decomposition)
# ============================================================
pp = pd.concat([pd.read_csv(PAIRED_DIR / f"{s}.csv") for s in scenario_info_v6["scenario"]], ignore_index=True)
pp[["scenario_type", "intensity"]] = pp["scenario"].str.extract(
    r"^(?P<scenario_type>[a-z]+)_(?P<intensity>weak|moderate|strong)")
B = pp["GPP_B"]
pp["full"] = 100 * (pp["GPP_F"] / B - 1)
pp["direct"] = 100 * ((pp["GPP_D"] - B) + (pp["GPP_F"] - pp["GPP_C"])) / 2 / B       # Shapley
pp["canopy"] = 100 * ((pp["GPP_C"] - B) + (pp["GPP_F"] - pp["GPP_D"])) / 2 / B
pp["direct_only_D"] = 100 * (pp["GPP_D"] / B - 1)      # weather changed only, EVI2 fixed at the model baseline (one-sided, for reference)
pp["area_w"] = official_area(pp)

by = ["crop", "scenario_type", "intensity"]


def _gb_col(h, col):
    s = h.groupby(["scenario"] + by).apply(lambda g: wmean(g, col)).rename(col).reset_index()
    return s.groupby(by)[col].mean()


paired = pd.concat({c: _gb_col(pp, c) for c in ["full", "direct", "canopy", "direct_only_D"]}, axis=1)
paired["direct share"] = paired["direct"] / paired["full"]
paired["canopy share"] = paired["canopy"] / paired["full"]
paired = paired.reindex(pd.MultiIndex.from_product([CROP_ORDER, ["drought", "heatwave", "compound"],
                                                    ["weak", "moderate", "strong"]], names=by))
print("Paired decomposition (GB, %; direct + canopy = full chain)")
display(paired.rename(index=CROP_LABEL, level="crop").round(3))

# ---------- Comparison with the original results ----------
old_chan = pd.read_csv(ROOT / "outputs" / "run_summary" / "34_channel_decomposition.csv").set_index(by)
cmp = pd.DataFrame({
    "full (old, Apr–Dec)": old_chan["full chain"],
    "full (new, all months)": paired["full"],
    "direct share (old, unpaired)": old_chan["direct share"],
    "direct share (new, Shapley)": paired["direct share"],
})
cmp["full: new − old"] = cmp["full (new, all months)"] - cmp["full (old, Apr–Dec)"]
print("Comparison with the original results: the full-chain difference comes from recomputing January–March; the direct-share difference comes from the paired decomposition")
display(cmp.xs("strong", level="intensity").rename(index=CROP_LABEL, level="crop").round(3))
print("Direct-pathway share under strong scenarios (drought, compound): old method vs paired decomposition")
display(cmp.xs("strong", level="intensity").query("scenario_type != 'heatwave'")
        [["direct share (old, unpaired)", "direct share (new, Shapley)"]]
        .rename(index=CROP_LABEL, level="crop").round(2))

summary_dir = ROOT / "outputs" / "run_summary"
paired.to_csv(summary_dir / "38_channel_decomposition_paired.csv")
cmp.to_csv(summary_dir / "39_channel_decomposition_old_vs_paired.csv")
print("Saved 38_channel_decomposition_paired.csv, 39_channel_decomposition_old_vs_paired.csv")
