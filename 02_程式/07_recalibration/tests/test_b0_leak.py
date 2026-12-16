#!/usr/bin/env python3
"""B0 與獨立實作的比對、評估折洩漏測試。使用真實共變項 + 合成分數 + 模擬結局(不讀真實分數)。

1. B0 = 計畫 8.1 的 M0 折外預測:以 statsmodels 公式介面(獨立建構設計矩陣)對每個外層折,
   用其餘 4 折擬合 y ~ age + age² + female + age:female + chip + PC1..PC10 + PRS_z,預測該折;
   與 run_84 的 B0 比較(數量:預測值、殘差標準差、區間端點;二元:預期風險)。
2. 洩漏測試(8.4,外層第 1 折;8.5 時間切分):
   (a) 把評估列的結局打亂並加上 +1000(或二元翻轉),重跑 → 評估列的所有方法預測(含 R2)必須逐位相同;
   (b) 擾動評估列的共變項與 PRS → 所有由訓練部分估計的量(M0 係數、σ、B1/B2/R1 參數、情境中心尺度、R2 的 q;
       8.5 另含 PRS 平均與標準差、PC1 切點、遺傳距離中心)必須逐位相同。
輸出:03_中間結果/recal_dev/SYNTH_b0_independent_check.csv、SYNTH_leakage_test.csv
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import rc_common as RC  # noqa: E402
import run_recal as RR  # noqa: E402
import run_generalization as RG  # noqa: E402
from rc_pipeline import run_84, fit_apply  # noqa: E402

OD = RC.out_dir("recal", True)
ENGINE = os.environ.get("R2_ENGINE", "hgb")


def b0_check():
    import statsmodels.formula.api as smf
    import statsmodels.api as sm
    rows = []
    for trait, score in (("height", "SYN001"), ("t2d", "SYN002")):
        df, kind, _ = RR.prepare(trait, score, True, "sim")
        oof, _, _ = run_84(df, RC.design_C(df), kind, run_r2=False)
        d = pd.DataFrame({"y": df.y.values, "age": df.age.values, "female": df.female.values,
                          "twb2": (df.chip.values == "TWB2").astype(float), "z": df.z.values,
                          **{f"PC{i}": df[f"PC{i}"].values for i in range(1, 11)}})
        f = "y ~ age + I(age**2) + female + age:female + twb2 + " + " + ".join(f"PC{i}" for i in range(1, 11)) + " + z"
        lp = np.empty(len(d)); sig = np.empty(len(d))
        for k in range(1, 6):
            tr, ev = df.fold5.values != k, df.fold5.values == k
            if kind == "quant":
                m = smf.ols(f, d[tr]).fit()
                lp[ev] = m.predict(d[ev])
                sig[ev] = np.sqrt(m.scale)
            else:
                m = smf.glm(f, d[tr], family=sm.families.Binomial()).fit(tol=1e-12)
                lp[ev] = m.predict(d[ev], which="linear") if "which" in m.predict.__code__.co_varnames else np.log(m.predict(d[ev]) / (1 - m.predict(d[ev])))
        if kind == "quant":
            rows += [dict(性狀=trait, 比較="B0 預測值 對 statsmodels OLS 折外預測", 最大絕對差=np.max(np.abs(oof["B0"]["mu"] - lp)),
                          尺度=f"結局標準差 {np.std(d.y):.3g}"),
                     dict(性狀=trait, 比較="B0 殘差標準差 對 statsmodels sqrt(scale)", 最大絕對差=np.max(np.abs(oof["B0"]["sd"] - sig))),
                     dict(性狀=trait, 比較="B0 90% 區間端點 對 獨立計算(預測值 ± 1.645σ)",
                          最大絕對差=max(np.max(np.abs(oof["B0"]["lo"] - (lp - 1.645 * sig))), np.max(np.abs(oof["B0"]["hi"] - (lp + 1.645 * sig)))))]
        else:
            p1 = 1 / (1 + np.exp(-oof["B0"]["lp"])); p2 = 1 / (1 + np.exp(-lp))
            rows += [dict(性狀=trait, 比較="B0 logit 對 statsmodels GLM 折外預測", 最大絕對差=np.max(np.abs(oof["B0"]["lp"] - lp))),
                     dict(性狀=trait, 比較="B0 預期風險 對 statsmodels", 最大絕對差=np.max(np.abs(p1 - p2)))]
    df = pd.DataFrame(rows)
    RC.write_csv(df, os.path.join(OD, "SYNTH_b0_independent_check.csv"))
    return df


def _flat(params):
    """把參數字典攤平成 {名稱: 陣列} 以便逐位比較。"""
    out = {}

    def rec(pfx, v):
        if isinstance(v, dict):
            for k, x in v.items():
                rec(f"{pfx}/{k}", x)
        elif v is None:
            out[pfx] = np.array([np.nan])
        elif isinstance(v, (list, tuple)) and v and isinstance(v[0], str):
            out[pfx] = np.array([hash(tuple(v))], dtype=float)
        elif isinstance(v, str):
            out[pfx] = np.array([hash(v)], dtype=float)
        else:
            try:
                out[pfx] = np.atleast_1d(np.asarray(v, dtype=float))
            except (TypeError, ValueError):
                pass
    rec("", params)
    return out


def _cmp_params(p1, p2):
    a, b = _flat(p1), _flat(p2)
    keys = sorted(set(a) | set(b))
    diff = 0.0
    miss = [k for k in keys if k not in a or k not in b]
    for k in keys:
        if k in a and k in b:
            x, y = a[k], b[k]
            if x.shape != y.shape:
                return np.inf, len(keys), miss + [k]
            dd = np.abs(x - y)
            dd = dd[~(np.isnan(x) & np.isnan(y))]
            diff = max(diff, float(dd.max()) if dd.size else 0.0)
    return diff, len(keys), miss


def _cmp_preds(a, b):
    m = 0.0
    for meth in a:
        for k, v in a[meth].items():
            if v is None:
                continue
            w = b[meth][k]
            same_nan = np.isnan(v) & np.isnan(w)
            dd = np.abs(v - w)[~same_nan]
            m = max(m, float(dd.max()) if dd.size else 0.0)
    return m


def leak_84(trait, score):
    df, kind, _ = RR.prepare(trait, score, True, "sim")
    Xc = RC.design_C(df)
    fold = df.fold5.values
    tr, ev = np.flatnonzero(fold != 1), np.flatnonzero(fold == 1)
    base = fit_apply(df, Xc, tr, ev, fold[tr], kind, run_r2=(kind == "quant"), r2_engine=ENGINE)
    rows = []
    # (a) 打亂評估列結局
    d2 = df.copy()
    rng = np.random.default_rng(1)
    yv = d2.y.values.copy()
    yv[ev] = (yv[ev][rng.permutation(len(ev))] + 1000) if kind == "quant" else 1 - yv[ev]
    d2["y"] = yv
    r2 = fit_apply(d2, Xc, tr, ev, fold[tr], kind, run_r2=(kind == "quant"), r2_engine=ENGINE)
    rows.append(dict(測試=f"8.4 {trait}:評估折結局打亂/翻轉後,評估折預測的最大差", 最大差=_cmp_preds(base[0], r2[0]),
                     方法=",".join(k for k in base[0] if not k.startswith("_"))))
    pd_, npar, miss = _cmp_params(base[1], r2[1])
    rows.append(dict(測試=f"8.4 {trait}:評估折結局打亂後,訓練估計量的最大差", 最大差=pd_, 方法=f"比較 {npar} 個量;缺漏 {miss}"))
    # (b) 擾動評估列的共變項與 PRS
    d3 = df.copy()
    for c in ["age"] + [f"PC{i}" for i in range(1, 11)]:
        v = d3[c].values.astype(float).copy()
        v[ev] = v[ev] + rng.standard_normal(len(ev)) * 3
        d3[c] = v
    v = d3.z.values.copy(); v[ev] = v[ev] * 2 + 1; d3["z"] = v
    e = d3.edu4.values.copy(); e[ev] = "國中以下"; d3["edu4"] = e
    c = d3.chip.values.copy(); c[ev] = "TWB1"; d3["chip"] = c
    r3 = fit_apply(d3, RC.design_C(d3), tr, ev, fold[tr], kind, run_r2=(kind == "quant"), r2_engine=ENGINE)
    pd_, npar, miss = _cmp_params(base[1], r3[1])
    rows.append(dict(測試=f"8.4 {trait}:評估折共變項、PRS、教育、晶片擾動後,訓練估計量的最大差", 最大差=pd_, 方法=f"比較 {npar} 個量;缺漏 {miss}"))
    return rows


def leak_85(trait, score, split="time"):
    kind = RC.trait_kind(trait)
    dfall = RC.load_base(trait)
    raw = RC.load_score(score, "S", "main", True).reindex(dfall.geno_id.values).values
    z, _, _ = RC.standardize(raw, np.ones(len(dfall), bool))
    dfall["y"] = np.where(np.isfinite(dfall.y.values), RC.simulate_outcome(dfall, z, kind, f"{trait}|{score}"), np.nan)
    tr_m, ev_m = RC.split_masks(dfall, split)
    run = lambda d: RG.prepare_split(d, trait, score, split, True, "sim", kind)
    rows = []
    d0, tr, ev, info0 = run(dfall)
    base = fit_apply(d0, RC.design_C(d0), tr, ev, d0.fold5.values[tr], kind, run_r2=(kind == "quant"), r2_engine=ENGINE)
    # (a) 評估部分結局打亂
    d1 = dfall.copy()
    yv = d1.y.values.copy()
    idx = np.flatnonzero(ev_m & np.isfinite(yv))
    rng = np.random.default_rng(2)
    yv[idx] = (yv[idx][rng.permutation(len(idx))] + 1000) if kind == "quant" else 1 - yv[idx]
    d1["y"] = yv
    dd, tr1, ev1, info1 = run(d1)
    r1 = fit_apply(dd, RC.design_C(dd), tr1, ev1, dd.fold5.values[tr1], kind, run_r2=(kind == "quant"), r2_engine=ENGINE)
    rows.append(dict(測試=f"8.5 {split} {trait}:評估部分結局打亂後,評估預測的最大差", 最大差=_cmp_preds(base[0], r1[0])))
    # (b) 擾動評估部分的 PRS 原始分數與 PC
    orig = RG.load_score

    def pert(pgs, vs, imp, syn):
        s = orig(pgs, vs, imp, syn)
        m = pd.Series(ev_m, index=dfall.geno_id.values).reindex(s.index).fillna(False).values
        v = s.values.copy(); v[m] = v[m] + 0.05
        return pd.Series(v, index=s.index)

    RG.load_score = pert
    try:
        d2 = dfall.copy()
        for c in [f"PC{i}" for i in range(1, 11)]:
            v = d2[c].values.copy(); v[ev_m] = v[ev_m] + 0.01; d2[c] = v
        dd2, tr2, ev2, info2 = run(d2)
        r2 = fit_apply(dd2, RC.design_C(dd2), tr2, ev2, dd2.fold5.values[tr2], kind, run_r2=(kind == "quant"), r2_engine=ENGINE)
    finally:
        RG.load_score = orig
    pd_, npar, miss = _cmp_params(base[1], r2[1])
    pre = max(abs(info0["prs_mean"] - info2["prs_mean"]), abs(info0["prs_sd"] - info2["prs_sd"]),
              float(np.max(np.abs(np.array(info0["pc1_cuts"]) - np.array(info2["pc1_cuts"])))),
              float(np.max(np.abs(info0["gd_center"] - info2["gd_center"]))), float(np.max(np.abs(info0["gd_scale"] - info2["gd_scale"]))))
    rows.append(dict(測試=f"8.5 {split} {trait}:評估部分 PRS 與 PC 擾動後,訓練估計量的最大差", 最大差=pd_, 方法=f"比較 {npar} 個量;缺漏 {miss}"))
    rows.append(dict(測試=f"8.5 {split} {trait}:同上,PRS 平均/標準差、PC1 切點、遺傳距離中心/尺度的最大差", 最大差=pre))
    # 正向對照:擾動訓練部分應改變估計量(確認測試有鑑別力)
    d4 = dfall.copy()
    v = d4.PC1.values.copy(); v[tr_m] = v[tr_m] + 0.01; d4["PC1"] = v
    _, _, _, info4 = run(d4)
    rows.append(dict(測試=f"8.5 {split} {trait}(正向對照):擾動訓練部分 PC1 後,PC1 切點的差(應 > 0)",
                     最大差=float(np.max(np.abs(np.array(info0["pc1_cuts"]) - np.array(info4["pc1_cuts"]))))))
    return rows


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    which = sys.argv[1:] or ["b0", "leak"]
    if "b0" in which:
        print(b0_check().to_string())
    if "leak" in which:
        rows = []
        for t, s in (("t2d", "SYN002"), ("height", "SYN001")):
            rows += leak_84(t, s)
            rows += leak_85(t, s)
        df = pd.DataFrame(rows)
        df["通過"] = [(r["最大差"] > 0) if "正向對照" in r["測試"] else (r["最大差"] == 0) for _, r in df.iterrows()]
        df["R2引擎"] = ENGINE
        RC.write_csv(df, os.path.join(OD, "SYNTH_leakage_test.csv"))
        print(df.to_string())
