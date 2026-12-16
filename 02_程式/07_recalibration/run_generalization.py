#!/usr/bin/env python3
"""計畫 8.5:內部泛化(時間;只用 TWB2 訓練;留一區 ×4)。

每個切分在訓練部分重跑完整流程,評估部分只套用:
  * PRS:用該切分的補值版本(load_score(impute=切分)),以訓練部分(分析母群)的平均與標準差標準化;
  * 遺傳距離:PC1–PC10 各除以訓練部分的標準差,到訓練部分中心的歐氏距離;
  * PC1 四分位切點:訓練部分(分析母群)內計算,同值歸較低組,評估個案依此切點分組;
  * M0、內層交叉擬合(訓練部分內以 fold5 的 5 個折為內層折)、B1/B2/R1、情境中心與尺度、教育眾數組;
  * R2:訓練部分中 conf_cal=False 者訓練、conf_cal=True 者校正。
評估部分輸出:全體與各主要子群的準確度(數量:7.1 的增量 R²(E1)與 M0 套用的增量 R²;二元:7.2 的 AUC(E3))
與校準(數量:覆蓋率、偏差、寬度、區間評分;二元:O/E、校準斜率),各方法、95% CI(評估個案 bootstrap)。

用法:run_generalization.py --trait height --score PGS002803 --synthetic [--splits time twb2 region_北 ...]
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rc_common import (load_base, load_score, standardize, trait_kind, simulate_outcome, design_C, frozen_status,
                       rule_status, out_dir, der_dir, prefix, write_csv, MAIN_FACETS, N_BOOT, SPLITS, split_masks,
                       quartile_cuts, assign_quartile, mask_n, nonconstant)  # noqa: E402
from rc_pipeline import fit_apply  # noqa: E402
import rc_common as _RC  # noqa: E402
RC_SCORE_FILES = lambda: _RC.SCORE_FILES_USED
from rc_models import M0  # noqa: E402
from rc_metrics import evaluate, make_groups  # noqa: E402
from rc_output import mask_subgroup, params_rows  # noqa: E402


def prepare_split(dfall, trait, score, split, synthetic, outcome, kind):
    """dfall:分析母群全體(含結局缺失者)。回傳 (df 樣本, tr idx, ev idx, 前處理資訊)。"""
    tr_m, ev_m = split_masks(dfall, split)
    raw = load_score(score, "S", split, synthetic).reindex(dfall.geno_id.values).values
    z, mu, sd = standardize(raw, tr_m)
    d = dfall.copy()
    d["z"] = z
    P = d[[f"PC{i}" for i in range(1, 11)]].values
    c, s = P[tr_m].mean(0), P[tr_m].std(0, ddof=1)
    d["d"] = np.sqrt((((P - c) / s) ** 2).sum(1))
    cuts = quartile_cuts(d.PC1.values[tr_m])
    d["pc1_q"] = assign_quartile(d.PC1.values, cuts)
    keep = np.isfinite(d.y.values) & np.isfinite(d.z.values) & (tr_m | ev_m)
    info = dict(prs_mean=mu, prs_sd=sd, pc1_cuts=cuts, gd_center=c, gd_scale=s,
                n_train_pop=int(tr_m.sum()), n_eval_pop=int(ev_m.sum()))
    d["_tr"], d["_ev"] = tr_m, ev_m
    d = d[keep].reset_index(drop=True)
    return d, np.flatnonzero(d._tr.values), np.flatnonzero(d._ev.values), info


def run_split(dfall, trait, score, split, synthetic, outcome, kind, run_r2=True, r2_engine="hgb", nboot=N_BOOT, timer=None):
    d, tr, ev, info = prepare_split(dfall, trait, score, split, synthetic, outcome, kind)
    Xc = design_C(d)
    inner = d.fold5.values[tr]
    preds, params, notes = fit_apply(d, Xc, tr, ev, inner, kind, run_r2, r2_engine, timer)
    y_ev = d.y.values[ev]
    # M0 不含 PRS(M0 套用的增量 R² 的分母)
    keep = nonconstant(Xc, tr)
    m0n = M0(kind, use_prs=False).fit(Xc[tr], d.z.values[tr], d.y.values[tr], keep)
    _, _, lp0 = m0n.predict(Xc[ev], d.z.values[ev])
    methods = [m for m in ("B0", "B1", "B2", "R1", "R2") if m in preds]
    pp = {}
    for m in methods:
        pp[m] = dict(lo=preds[m]["lo"], hi=preds[m]["hi"], mu=preds[m].get("mu")) if kind == "quant" else dict(lp=preds[m]["lp"])
    if kind == "quant":
        extra = dict(Xc=Xc[ev], z=d.z.values[ev], sse_m0=(y_ev - preds["B0"]["mu"]) ** 2, sse_m0_noprs=(y_ev - lp0) ** 2)
    else:
        extra = dict(z=d.z.values[ev])
    de = d.iloc[ev]
    labels = {col: de[col].values for _, col, _ in MAIN_FACETS}
    groups = make_groups(labels)
    # 可分析:凍結表的評估角色;PC1 四分位因切點改由訓練部分估計,依 4.4 規則以實際人數判定
    use_frozen = not (synthetic and outcome == "sim")
    fz = frozen_status(trait, f"{split}_eval") if use_frozen else {}
    an, why = {}, {}
    for facet, col, levels in MAIN_FACETS:
        for l in levels:
            if use_frozen and facet != "PC1 四分位" and (facet, l) in fz:
                an[(facet, l)], why[(facet, l)] = fz[(facet, l)]
            else:
                m = labels[col] == l
                n = int(m.sum())
                ca = int(y_ev[m].sum()) if kind == "binary" else None
                an[(facet, l)], why[(facet, l)] = rule_status(kind, n, ca, (n - ca) if ca is not None else None)
    sub, comp = evaluate(kind, y_ev, pp, groups, an, extra=extra, nrep=nboot)
    sub["不足原因"] = [why.get((f, l), "") for f, l in zip(sub["面向"], sub["子群"])]
    ind = pd.DataFrame({"geno_id": de.geno_id.values})
    for m in methods:
        for k2, v in preds[m].items():
            if v is not None:
                ind[f"{m}_{k2}"] = v
    return dict(sub=sub, comp=comp, params=params, notes=notes, info=info, n_tr=len(tr), n_ev=len(ev), ind=ind)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trait", required=True)
    ap.add_argument("--score", required=True)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--outcome", choices=["sim", "real"], default="sim")
    ap.add_argument("--splits", nargs="*", default=SPLITS)
    ap.add_argument("--r2-engine", choices=["gbr", "hgb"], default="hgb")
    ap.add_argument("--no-r2", action="store_true")
    ap.add_argument("--nboot", type=int, default=N_BOOT)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    if not a.synthetic:
        a.outcome = "real"
    kind = trait_kind(a.trait)
    T = {}
    t0 = time.perf_counter()
    dfall = load_base(a.trait)
    if a.synthetic and a.outcome == "sim":
        # 結局只產生一次(由主版本合成分數在分析母群標準化後產生),各切分共用
        raw = load_score(a.score, "S", "main", True).reindex(dfall.geno_id.values).values
        z, _, _ = standardize(raw, np.ones(len(dfall), bool))
        ysim = simulate_outcome(dfall, z, kind, f"{a.trait}|{a.score}")
        dfall["y"] = np.where(np.isfinite(dfall.y.values), ysim, np.nan)
    subs, comps, prow, nrow, pre = [], [], [], [], []
    P = prefix(a.synthetic)
    key = f"{a.trait}__{a.score}{a.tag}"
    for sp in a.splits:
        ts = time.perf_counter()
        r = run_split(dfall, a.trait, a.score, sp, a.synthetic, a.outcome, kind, not a.no_r2, a.r2_engine, a.nboot, T)
        T[f"切分 {sp}"] = time.perf_counter() - ts
        s = mask_subgroup(r["sub"], kind)
        s["人數處理"] = ""
        if sp.startswith("region_"):
            # lead 補充 4:留一區表的子群人數(與病例數)四捨五入到 10 位,避免與 8.4 全體相減得出 <10 的格;全體列不改
            sub_rows = s["面向"] != "全體"
            for c in ("n", "病例數"):
                if c in s:
                    s.loc[sub_rows, c] = [v if isinstance(v, str) else int(round(float(v), -1)) for v in s.loc[sub_rows, c]]
            s.loc[sub_rows, "人數處理"] = "子群人數與病例數四捨五入到 10 位"
        s.insert(0, "切分", sp)
        subs.append(s)
        c = r["comp"]
        c.insert(0, "切分", sp)
        comps.append(c)
        prow += [dict(切分=sp, **x) for x in params_rows("訓練部分全體", r["params"], kind)]
        nrow += [(sp,) + t for t in r["notes"]]
        inf = r["info"]
        pre.append(dict(切分=sp, 訓練人數_分析樣本=mask_n(r["n_tr"]), 評估人數_分析樣本=mask_n(r["n_ev"]),
                        訓練人數_分析母群=mask_n(inf["n_train_pop"]), 評估人數_分析母群=mask_n(inf["n_eval_pop"]),
                        PRS平均_訓練=inf["prs_mean"], PRS標準差_訓練=inf["prs_sd"],
                        PC1切點_訓練=";".join(f"{v:.4g}" for v in inf["pc1_cuts"]),
                        遺傳距離中心_PC1至PC10=";".join(f"{v:.4g}" for v in inf["gd_center"])))
        r["ind"].to_parquet(os.path.join(der_dir(a.synthetic), f"{P}gen_pred__{key}__{sp}.parquet"), index=False)
        print(f"[run_generalization] {key} {sp} 完成 {T[f'切分 {sp}']:.1f} 秒", flush=True)
    for f in sorted(RC_SCORE_FILES()):
        nrow.append(("全部", "分數檔", "", f"實際讀取:{f}"))
    od = out_dir("gen", a.synthetic)
    meta = dict(性狀=a.trait, 分數=a.score, 類型=kind, 合成=a.synthetic, 結局=a.outcome, R2引擎=a.r2_engine, bootstrap次數=a.nboot)
    sub = pd.concat(subs, ignore_index=True)
    comp = pd.concat(comps, ignore_index=True)
    for c, v in list(meta.items())[::-1]:
        sub.insert(0, c, v)
        comp.insert(0, c, v)
    write_csv(sub, os.path.join(od, f"{P}gen_subgroup__{key}.csv"))
    write_csv(comp, os.path.join(od, f"{P}gen_compare__{key}.csv"))
    pt = pd.DataFrame(prow)
    pt.insert(0, "分數", a.score)
    pt.insert(0, "性狀", a.trait)
    write_csv(pt, os.path.join(od, f"{P}gen_params__{key}.csv"))
    write_csv(pd.DataFrame(nrow, columns=["切分", "模型", "層", "註記"]), os.path.join(od, f"{P}gen_notes__{key}.csv"))
    write_csv(pd.DataFrame(pre), os.path.join(od, f"{P}gen_preprocessing__{key}.csv"))
    T["總計"] = time.perf_counter() - t0
    write_csv(pd.DataFrame([dict(性狀=a.trait, 分數=a.score, 類型=kind, R2引擎=a.r2_engine, 階段=k, 秒=round(v, 2))
                            for k, v in T.items()]), os.path.join(od, f"{P}gen_timing__{key}.csv"))
    print(f"[run_generalization] {key} 全部完成 {T['總計']:.1f} 秒", flush=True)


if __name__ == "__main__":
    main()
