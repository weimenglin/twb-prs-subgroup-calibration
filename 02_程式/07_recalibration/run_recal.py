#!/usr/bin/env python3
"""計畫 8.3–8.4:對一個「性狀 × PRS」執行 B0、B1、B2、R1、R2 的巢狀交叉擬合、子群指標、D 與成對 bootstrap。

用法:
  run_recal.py --trait height --score PGS002803 --synthetic [--outcome sim|real] [--r2-engine gbr|hgb] [--no-r2]
  (真實模式:不加 --synthetic;本階段被 load_score 拒絕。)
輸出(彙總;遮蔽 <10):
  合成:03_中間結果/recal_dev/SYNTH_recal_{subgroup,compare,params,notes,timing}__{trait}__{score}.csv
  真實:03_中間結果/recalibration/recal_…
個人層級預測:~/twb_work/derived/prs_calib/recal_dev/(合成)或 recalibration/(真實)。
"""
import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rc_common import (load_base, load_score, standardize, trait_kind, simulate_outcome, design_C, frozen_status,
                       rule_status, out_dir, der_dir, prefix, write_csv, MAIN_FACETS, N_BOOT, mask_n)  # noqa: E402
from rc_pipeline import run_84, report_fits  # noqa: E402
from rc_metrics import evaluate, make_groups  # noqa: E402
from rc_output import mask_subgroup, params_rows, report_rows  # noqa: E402


def prepare(trait, score, synthetic, outcome):
    """回傳 (df 分析樣本, kind, 樣本說明)。PRS 在分析母群(全部 101,051 人中有分數者)標準化。"""
    kind = trait_kind(trait)
    df = load_base(trait)
    raw = load_score(score, "S", "main", synthetic).reindex(df.geno_id.values).values
    z, mu, sd = standardize(raw, np.ones(len(df), bool))
    df["z"] = z
    if synthetic and outcome == "sim":
        ysim = simulate_outcome(df, z, kind, f"{trait}|{score}")
        df["y"] = np.where(np.isfinite(df.y.values), ysim, np.nan)    # 沿用真實性狀的可判定樣本(只用其缺失型態)
    df["d"] = df.gdist.values
    keep = np.isfinite(df.y.values) & np.isfinite(df.z.values)
    info = dict(n_pop=len(df), n_sample=int(keep.sum()), prs_mean=mu, prs_sd=sd)
    return df[keep].reset_index(drop=True), kind, info


def analyzable_map(trait, df, kind, use_frozen, role="all"):
    out, why = {}, {}
    fz = frozen_status(trait, role) if use_frozen else {}
    for facet, col, levels in MAIN_FACETS:
        for l in levels:
            if use_frozen and (facet, l) in fz:
                out[(facet, l)], why[(facet, l)] = fz[(facet, l)]
            else:
                m = df[col].values == l
                n = int(m.sum())
                if kind == "binary":
                    ca = int(df.y.values[m].sum())
                    out[(facet, l)], why[(facet, l)] = rule_status(kind, n, ca, n - ca)
                else:
                    out[(facet, l)], why[(facet, l)] = rule_status(kind, n)
    return out, why


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trait", required=True)
    ap.add_argument("--score", required=True)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--outcome", choices=["sim", "real"], default="sim",
                    help="合成模式下的結局:sim = 以已知模型產生(預設);real = 真實表型(合成 PRS 與之無關)")
    ap.add_argument("--r2-engine", choices=["gbr", "hgb"], default="hgb")
    ap.add_argument("--no-r2", action="store_true")
    ap.add_argument("--nboot", type=int, default=N_BOOT)
    ap.add_argument("--tag", default="", help="輸出檔名附加字串(測試用)")
    a = ap.parse_args(argv)
    if not a.synthetic and a.outcome == "sim":
        a.outcome = "real"
    T = {}
    t0 = time.perf_counter()
    df, kind, info = prepare(a.trait, a.score, a.synthetic, a.outcome)
    T["讀取與準備"] = time.perf_counter() - t0
    Xc = design_C(df)
    t1 = time.perf_counter()
    oof, allp, notes = run_84(df, Xc, kind, run_r2=not a.no_r2, r2_engine=a.r2_engine, timer=T)
    T["8.4 擬合合計"] = time.perf_counter() - t1
    methods = [m for m in ("B0", "B1", "B2", "R1", "R2") if m in oof]
    # ---------- 指標與 bootstrap
    t2 = time.perf_counter()
    y = df.y.values
    preds = {}
    for m in methods:
        if kind == "quant":
            preds[m] = dict(lo=oof[m]["lo"], hi=oof[m]["hi"], mu=oof[m].get("mu"))
        else:
            preds[m] = dict(lp=oof[m]["lp"])
    labels = {col: df[col].values for _, col, _ in MAIN_FACETS}
    groups = make_groups(labels)
    use_frozen = not (a.synthetic and a.outcome == "sim")
    an, why = analyzable_map(a.trait, df, kind, use_frozen)
    sub, comp = evaluate(kind, y, preds, groups, an, nrep=a.nboot)
    sub["不足原因"] = [why.get((f, l), "") for f, l in zip(sub["面向"], sub["子群"])]
    T["指標與 bootstrap"] = time.perf_counter() - t2
    # ---------- 報告用擬合
    b0 = dict(mC=oof["_M0parts"]["mC"], s=oof["_M0parts"]["s"], lp=oof["B0"]["mu" if kind == "quant" else "lp"])
    res, spec = report_fits(df, kind, b0)
    # ---------- 輸出
    P = prefix(a.synthetic)
    od = out_dir("recal", a.synthetic)
    key = f"{a.trait}__{a.score}{a.tag}"
    meta = dict(性狀=a.trait, 分數=a.score, 類型=kind, 合成=a.synthetic, 結局=a.outcome, R2引擎=a.r2_engine,
                分析樣本=mask_n(info["n_sample"]), bootstrap次數=a.nboot)
    sub = mask_subgroup(sub, kind)
    for c, v in list(meta.items())[::-1]:
        sub.insert(0, c, v)
        comp.insert(0, c, v)
    write_csv(sub, os.path.join(od, f"{P}recal_subgroup__{key}.csv"))
    write_csv(comp, os.path.join(od, f"{P}recal_compare__{key}.csv"))
    prow = []
    for k, p in allp.items():
        prow += params_rows(f"外層折 {k}", p, kind)
    prow += report_rows(res, kind)
    pt = pd.DataFrame(prow)
    pt.insert(0, "分數", a.score)
    pt.insert(0, "性狀", a.trait)
    write_csv(pt, os.path.join(od, f"{P}recal_params__{key}.csv"))
    notes.append(("全體", "情境向量", "", f"分析樣本中教育缺失(歸眾數組)人數:{mask_n(int(df.edu4.isna().sum()))}"))
    import rc_common as _RC
    for f in sorted(_RC.SCORE_FILES_USED):
        notes.append(("全體", "分數檔", "", f"實際讀取:{f}"))
    nt = pd.DataFrame(notes, columns=["外層折", "模型", "層", "註記"])
    write_csv(nt, os.path.join(od, f"{P}recal_notes__{key}.csv"))
    # 個人層級預測(DERIVED)
    ind = pd.DataFrame({"geno_id": df.geno_id.values, "fold5": df.fold5.values})
    for m in methods:
        for k2, v in oof[m].items():
            if v is not None:
                ind[f"{m}_{k2}"] = v
    ind["M0_mC"], ind["M0_s"] = oof["_M0parts"]["mC"], oof["_M0parts"]["s"]
    ind.to_parquet(os.path.join(der_dir(a.synthetic), f"{P}recal_pred__{key}.parquet"), index=False)
    T["總計"] = time.perf_counter() - t0
    tm = pd.DataFrame([dict(性狀=a.trait, 分數=a.score, 類型=kind, R2引擎=a.r2_engine, 階段=k, 秒=round(v, 2))
                       for k, v in T.items()])
    write_csv(tm, os.path.join(od, f"{P}recal_timing__{key}.csv"))
    print(f"[run_recal] {key} 完成;{kind};總計 {T['總計']:.1f} 秒;R2 {T.get('R2', 0):.1f} 秒", flush=True)
    return dict(oof=oof, df=df, sub=sub, comp=comp, params=allp, timing=T)


if __name__ == "__main__":
    main()
