# ============================================================
# Extra tests：笔记本中实际运行的 cell（按顺序；接在 v6 notebook 末尾，依赖其中已定义的对象）
#   ENGINE, BASE_PRED, predict_crop, build_X, aggregate, make_scenario, add_water_features_weekly,
#   flat, DYN_VARS, CLIM_BASE, intensities, scenario_info_v6, PARTS_DIR, hi_out_dir, gpp_model,
#   EVI2_crop_models, X_names, X_names_EVI, keys, crop_names, official_area, wmean, CROP_ORDER, CROP_LABEL, ROOT
# ============================================================

# %% [markdown]
# # Extra tests
# 
# 针对审稿意见的补充检验，按顺序运行：
# 1. **情景缓存核对**：在新目录里抽样重算 6 个情景，与现有缓存逐行比较。
# 2. **配对通道分解**（同时修正 1–3 月截断）：在新目录里重算全部 108 个情景，全年重新预测。
#    - 每个情景算四组 GPP：B 基线、F 完整链条、D 只有直接途径（EVI2 固定为模型基线）、C 只有冠层途径（气象固定为基线）；
#    - 用对称（Shapley）分解给出直接途径和冠层途径的贡献；
#    - 保存版本记录（manifest）。
# 3. 分解结果汇总，并和原结果对比：通道占比的变化，以及 1–3 月截断对完整链条的影响。

# %% Extra test 1 —— 情景缓存核对
# ============================================================
# Extra test 1：情景缓存是否由当前模型生成
#   抽 6 个情景（3 种类型 × 弱、强），按原流程在新目录里重算，与 PARTS_DIR 中的缓存逐行比较
#   只读旧缓存，不改动任何已有文件
# ============================================================
import time
import hashlib

CHECK_DIR = hi_out_dir / "cache_check"
CHECK_DIR.mkdir(parents=True, exist_ok=True)

# 缓存文件的生成时间
_mt = pd.Series({p.name: pd.Timestamp(p.stat().st_mtime, unit="s") for p in PARTS_DIR.glob("*.csv")})
print(f"缓存文件 {len(_mt)} 个，生成时间 {_mt.min():%Y-%m-%d %H:%M} — {_mt.max():%Y-%m-%d %H:%M}")

check_rows = (scenario_info_v6.groupby(["type", "intensity"]).head(1)
              .query("intensity in ['weak', 'strong']").reset_index(drop=True))
print("抽查情景：", list(check_rows["scenario"]))

res_check = []
for _, row in check_rows.iterrows():
    t0 = time.time()
    cf = make_scenario(CLIM_BASE, scenario_type=row["type"], params=intensities[row["intensity"]],
                       drought_start=int(row["ds"]), drought_duration=int(row["dd"]),
                       heat_start=int(row["hs"]), heat_duration=int(row["hd"]))
    cf = add_water_features_weekly(cf)
    dyn = {v: flat(cf, v) for v in DYN_VARS}
    out = []
    for crop in crop_names:                                   # 与原流程完全相同（sel_scen：4 月起）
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
print("结论：", "缓存与当前模型一致（相对差 < 1e-4）" if ok else "缓存与当前模型不一致 → 需要全部重算（下一个 cell 会在新目录里重算）")

# %% [markdown]
# ## 配对通道分解（全部情景重算，全年重新预测）
# 
# | 组 | EVI2 | 气象和水分 |
# |---|---|---|
# | B 基线 | 模型基线 EVI2 | 基线 |
# | F 完整链条 | 模型情景 EVI2 | 情景 |
# | D 只有直接途径 | 模型基线 EVI2（固定） | 情景 |
# | C 只有冠层途径 | 模型情景 EVI2 | 基线 |
# 
# - **直接贡献** = [(D − B) + (F − C)] / 2；**冠层贡献** = [(C − B) + (F − D)] / 2；两者之和正好等于 F − B。四组共用同一个基线，所以能直接解释为两条途径的贡献。
# - **全年重新预测**：原流程只重算 4 月以后，这里每个样本都重算，干旱的水分记忆延续到次年 1–3 月的部分也算进去了。
# - 结果写到新目录 `v7_parts_paired/`，可以断点续跑。目录里保存 `manifest.json`，记录模型指纹、特征、强度参数和时间；模型变了会自动停下，不会和旧结果混在一起。
# - 预计耗时约为原情景循环的 3 倍（每个情景每种作物 1 次 EVI2 预测 + 3 次 GPP 预测）。

# %% Extra test 2 —— 配对通道分解（v7_parts_paired）
# ============================================================
# Extra test 2：配对通道分解（B / F / D / C 共用同一基线），全年重新预测，带版本记录
# ============================================================
import json
import hashlib
import time

PAIRED_DIR = hi_out_dir / "v7_parts_paired"
PAIRED_DIR.mkdir(parents=True, exist_ok=True)


def _model_fingerprint(m):
    """XGBoost 模型的 md5（模型内容变了指纹就变）"""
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
        raise RuntimeError(f"{PAIRED_DIR} 里已有不同版本的结果（模型或参数不同）。请换一个目录名或清空后再运行。")
    print("manifest 一致，继续断点续跑")
else:
    manifest["created"] = pd.Timestamp.now().isoformat(timespec="seconds")
    mf.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("已写入 manifest：", mf)


def gpp_pred(crop, dyn, evi):
    return np.clip(gpp_model.predict(build_X(ENGINE[crop], dyn, X_names, evi=evi)), 0, None).astype(np.float32)


# 基线（全年）：B 与 BASE_PRED 相同，这里直接用
done = sum((PAIRED_DIR / f"{s}.csv").exists() for s in scenario_info_v6["scenario"])
print(f"已完成 {done}/{len(scenario_info_v6)}")
t_all = time.time()
for _, row in tqdm(scenario_info_v6.iterrows(), total=len(scenario_info_v6), desc="配对分解"):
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
        gpp_F = gpp_pred(crop, dyn, evi_s)            # 完整链条
        gpp_D = gpp_pred(crop, dyn, evi_b)            # 只有直接途径
        gpp_C = gpp_pred(crop, BASE_DYN, evi_s)       # 只有冠层途径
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
print(f"完成，用时 {(time.time() - t_all) / 60:.1f} 分钟")

# %% Extra test 3 —— 汇总与新旧对比（38_/39_ CSV）
# ============================================================
# Extra test 3：配对分解汇总 + 与原结果对比
#   单元：区域 × 年 × 作物的 GPP 相对基线变化（%，物理换算下即单产变化）
#   全 GB：官方面积加权；每种作物 × 类型 × 强度取 12 种时间的平均（与原通道分解相同）
# ============================================================
pp = pd.concat([pd.read_csv(PAIRED_DIR / f"{s}.csv") for s in scenario_info_v6["scenario"]], ignore_index=True)
pp[["scenario_type", "intensity"]] = pp["scenario"].str.extract(
    r"^(?P<scenario_type>[a-z]+)_(?P<intensity>weak|moderate|strong)")
B = pp["GPP_B"]
pp["full"] = 100 * (pp["GPP_F"] / B - 1)
pp["direct"] = 100 * ((pp["GPP_D"] - B) + (pp["GPP_F"] - pp["GPP_C"])) / 2 / B       # Shapley
pp["canopy"] = 100 * ((pp["GPP_C"] - B) + (pp["GPP_F"] - pp["GPP_D"])) / 2 / B
pp["direct_only_D"] = 100 * (pp["GPP_D"] / B - 1)      # 只改气象、EVI2 固定为模型基线（单向，作参照）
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
print("配对分解（全 GB，%；直接 + 冠层 = 完整链条）")
display(paired.rename(index=CROP_LABEL, level="crop").round(3))

# ---------- 与原结果对比 ----------
old_chan = pd.read_csv(ROOT / "outputs" / "run_summary" / "34_channel_decomposition.csv").set_index(by)
cmp = pd.DataFrame({
    "full (old, Apr–Dec)": old_chan["full chain"],
    "full (new, all months)": paired["full"],
    "direct share (old, unpaired)": old_chan["direct share"],
    "direct share (new, Shapley)": paired["direct share"],
})
cmp["full: new − old"] = cmp["full (new, all months)"] - cmp["full (old, Apr–Dec)"]
print("与原结果对比：完整链条的差异来自 1–3 月是否重算；直接途径占比的差异来自配对分解")
display(cmp.xs("strong", level="intensity").rename(index=CROP_LABEL, level="crop").round(3))
print("强情景（干旱、复合）直接途径占比：旧方法 vs 配对分解")
display(cmp.xs("strong", level="intensity").query("scenario_type != 'heatwave'")
        [["direct share (old, unpaired)", "direct share (new, Shapley)"]]
        .rename(index=CROP_LABEL, level="crop").round(2))

summary_dir = ROOT / "outputs" / "run_summary"
paired.to_csv(summary_dir / "38_channel_decomposition_paired.csv")
cmp.to_csv(summary_dir / "39_channel_decomposition_old_vs_paired.csv")
print("已保存 38_channel_decomposition_paired.csv、39_channel_decomposition_old_vs_paired.csv")
