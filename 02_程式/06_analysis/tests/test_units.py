#!/usr/bin/env python3
"""單元檢查:引擎的各指標對照獨立寫法(statsmodels、sklearn、逐折手算),以及
「次數權重」對「實際展開重抽資料」的等價性。資料:分析母群的真實共變項與子群 + 模擬的性狀與 PRS。
輸出:03_中間結果/analysis_dev/SYNTH_test_units.csv(彙總:檢查項目、最大絕對差、容許值、是否通過)。"""
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from scipy.stats import norm, chi2

import an_lib as L
import infer as I
from engine import Engine, MQ, MB

OUT = os.path.join(L.OUT_DEV, "SYNTH_test_units.csv")
rows = []


def check(name, a, b, tol):
    a = np.atleast_1d(np.asarray(a, float))
    b = np.atleast_1d(np.asarray(b, float))
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.where(both_nan, 0.0, np.abs(a - b))
    m = float(np.nanmax(diff)) if diff.size else 0.0
    if np.any(np.isnan(a) != np.isnan(b)):
        m = np.inf
    ok = m <= tol
    rows.append(dict(check=name, n_values=int(a.size), max_abs_diff=m, tol=tol, passed=bool(ok)))
    print(f"  {'OK ' if ok else 'FAIL'} {name}: max|diff| = {m:.3g}(容許 {tol:g})", flush=True)


def raw_cov(d):
    a, f = d["age"], d["female"]
    return np.column_stack([np.ones(d["n"]), a, a * a, f, a * f, d["chip2"], d["pcs"]])


def sub_mask(d, facet, level):
    lv = [x for x in L.FACETS if x[0] == facet][0][2]
    return d["facets"][facet] == lv.index(level)


CHECK_GROUPS = [("全體", "全體"), ("性別", "女"), ("性別", "男"), ("年齡層", "≥60"), ("教育程度", "研究所以上"),
                ("晶片", "TWB1"), ("性別×年齡層", "女 ≥60"), ("PC1 四分位", "Q2")]


def gindex(eng, facet, level):
    return [i for i, g in enumerate(eng.groups) if g["facet"] == facet and g["level"] == level][0]


def main():
    t0 = time.time()
    base = L.read_base()
    n0 = len(base)
    rng = np.random.default_rng(12345)
    prs = rng.standard_normal(n0)
    age = base.age.values.astype(float)
    fem = base.female.values.astype(float)
    pc1 = base.PC1.values / base.PC1.std()
    # ---------------- 數量
    yq = 160 - 10 * fem + 0.05 * (age - 50) + 0.3 * pc1 + 3 * prs + rng.standard_normal(n0) * (5 + 1.5 * (age >= 60))
    yq[rng.random(n0) < 0.01] = np.nan
    d = L.build_trait_data(base, yq, prs, ttype="quant")
    eng = Engine(d)
    pt = eng.compute(np.ones(d["n"]), point=True)
    th = pt["theta"]
    Xr = raw_cov(d)
    XrF = np.column_stack([Xr, d["prs"]])
    y = d["y"]
    print("[數量性狀] 子群內巢狀迴歸(statsmodels OLS)")
    for facet, lv in CHECK_GROUPS:
        g = gindex(eng, facet, lv)
        m = sub_mask(d, facet, lv)
        X = Xr[m]
        keep = [0] + [j for j in range(1, X.shape[1]) if np.std(X[:, j]) > 0]
        fC = sm.OLS(y[m], X[:, keep]).fit()
        fF = sm.OLS(y[m], np.column_stack([X[:, keep], d["prs"][m]])).fit()
        check(f"E1 增量 R² {facet}/{lv}", th[g, MQ.index("inc_r2")], fF.rsquared - fC.rsquared, 1e-10)
        check(f"PRS 係數 {facet}/{lv}", th[g, MQ.index("beta_prs")], fF.params[-1], 1e-8)
        # 偏相關:殘差對殘差的相關
        rx = sm.OLS(d["prs"][m], X[:, keep]).fit().resid
        check(f"偏相關 {facet}/{lv}", th[g, MQ.index("partial_r")], np.corrcoef(fC.resid, rx)[0, 1], 1e-8)
    print("[數量性狀] M0 交叉擬合(逐折 statsmodels)與校準指標(直接計算)")
    yhat = np.empty(d["n"]); yhatC = np.empty(d["n"]); sig = np.empty(d["n"]); mC = np.empty(d["n"]); s = np.empty(d["n"])
    for k in range(5):
        tr, ev = d["fold"] != k, d["fold"] == k
        f = sm.OLS(y[tr], XrF[tr]).fit()
        fc = sm.OLS(y[tr], Xr[tr]).fit()
        yhat[ev] = XrF[ev] @ f.params
        yhatC[ev] = Xr[ev] @ fc.params
        sig[ev] = np.sqrt(f.scale)
        mC[ev] = Xr[ev] @ f.params[:-1]
        s[ev] = f.params[-1] * d["prs"][ev]
    check("M0 折外預測值", pt["oof"]["yhat"], yhat, 1e-8)
    check("M0 殘差標準差", pt["oof"]["sigma"], sig, 1e-9)
    e = y - yhat
    for facet, lv in CHECK_GROUPS:
        g = gindex(eng, facet, lv)
        m = sub_mask(d, facet, lv)
        ref = {}
        for nm, z in (("cov50", 0.6744897501960817), ("cov90", 1.645), ("cov95", 1.959963984540054)):
            ref[nm] = np.mean(np.abs(e[m]) <= z * sig[m])
        ref["width90"] = np.mean(2 * 1.645 * sig[m])
        Lo, Up = yhat[m] - 1.645 * sig[m], yhat[m] + 1.645 * sig[m]
        ref["winkler90"] = np.mean((Up - Lo) + 20 * np.clip(Lo - y[m], 0, None) + 20 * np.clip(y[m] - Up, 0, None))
        ref["mean_bias"] = np.mean(e[m])
        ref["m0_oof_inc_r2"] = 1 - np.sum(e[m] ** 2) / np.sum((y[m] - yhatC[m]) ** 2)
        ref["prs_cal_slope"] = sm.OLS(y[m] - mC[m], sm.add_constant(s[m])).fit().params[1]
        for nm, v in ref.items():
            check(f"{nm} {facet}/{lv}", th[g, MQ.index(nm)], v, 1e-9)
    # 十分位(全體):下側反累積分布切點
    srt = np.sort(yhat)
    N = len(srt)
    cuts = np.array([srt[int(np.ceil(k * N / 10)) - 1] for k in range(1, 10)])
    b = np.searchsorted(cuts, yhat, side="left")
    obs = pd.Series(y).groupby(b).mean().values
    check("預測值十分位 觀察平均(全體)", pt["dec"][0, :, 0], obs, 1e-9)
    # 弱效應規則用的 z:全樣本 OLS
    zfull = sm.OLS(y, XrF).fit().tvalues[-1]
    check("全體 M0 的 PRS |z|", eng.plan["m0_full"]["z_prs"], zfull, 1e-6)

    print("[數量性狀] 次數權重 vs 實際展開重抽")
    for b_ in range(3):
        w, idx = L.boot_weights(d["n"], b_)
        r1 = eng.compute(w)
        e2 = Engine(L.subset_data(d, np.sort(idx)), plan=eng.plan)
        r2 = e2.compute(np.ones(len(idx)))
        check(f"重抽 {b_}:全部指標(加權 vs 展開)", r1["theta"], r2["theta"], 1e-8)
        check(f"重抽 {b_}:十分位(加權 vs 展開)", r1["dec"], r2["dec"], 1e-8)

    # ---------------- 二元
    print("[二元性狀] 子群內邏輯斯、AUC(sklearn)、校準(statsmodels GLM)")
    eta = -2.2 + 0.04 * (age - 50) + 0.3 * fem + 0.5 * prs
    yb = (rng.random(n0) < 1 / (1 + np.exp(-eta))).astype(float)
    db = L.build_trait_data(base, yb, prs, ttype="binary")
    eb = Engine(db)
    pb = eb.compute(np.ones(db["n"]), point=True)
    tb = pb["theta"]
    y = db["y"]
    Xr = raw_cov(db)
    XrF = np.column_stack([Xr, db["prs"]])
    for facet, lv in CHECK_GROUPS:
        g = gindex(eb, facet, lv)
        m = sub_mask(db, facet, lv)
        check(f"AUC(PRS){facet}/{lv}", tb[g, MB.index("auc")], roc_auc_score(y[m], db["prs"][m]), 1e-10)
        X = Xr[m]
        keep = [0] + [j for j in range(1, X.shape[1]) if np.std(X[:, j]) > 0]
        glm = sm.GLM(y[m], np.column_stack([X[:, keep], db["prs"][m]]), family=sm.families.Binomial()).fit(tol=1e-12)
        check(f"log OR {facet}/{lv}", tb[g, MB.index("log_or")], glm.params[-1], 1e-6)
        fC = sm.OLS(y[m], X[:, keep]).fit()
        fF = sm.OLS(y[m], np.column_stack([X[:, keep], db["prs"][m]])).fit()
        r2o = fF.rsquared - fC.rsquared
        check(f"R²_o {facet}/{lv}", tb[g, MB.index("r2_o")], r2o, 1e-10)
        P = y[m].mean()
        Pall = y.mean()
        zf = lambda K: norm.pdf(norm.ppf(K))  # noqa: E731
        check(f"liability R²(i){facet}/{lv}", tb[g, MB.index("r2_l_kp")], r2o * P * (1 - P) / zf(P) ** 2, 1e-10)
        check(f"liability R²(ii){facet}/{lv}", tb[g, MB.index("r2_l_kall")],
              r2o * Pall * (1 - Pall) / zf(Pall) ** 2 * Pall * (1 - Pall) / (P * (1 - P)), 1e-10)
    lp = np.empty(db["n"]); lpC = np.empty(db["n"]); mC = np.empty(db["n"]); s = np.empty(db["n"])
    for k in range(5):
        tr, ev = db["fold"] != k, db["fold"] == k
        f = sm.GLM(y[tr], XrF[tr], family=sm.families.Binomial()).fit(tol=1e-12)
        fc = sm.GLM(y[tr], Xr[tr], family=sm.families.Binomial()).fit(tol=1e-12)
        lp[ev] = XrF[ev] @ f.params
        lpC[ev] = Xr[ev] @ fc.params
        mC[ev] = Xr[ev] @ f.params[:-1]
        s[ev] = f.params[-1] * db["prs"][ev]
    p = 1 / (1 + np.exp(-lp)); pC = 1 / (1 + np.exp(-lpC))
    check("M0 折外預期風險(二元)", pb["oof"]["p"], p, 1e-7)
    for facet, lv in CHECK_GROUPS:
        g = gindex(eb, facet, lv)
        m = sub_mask(db, facet, lv)
        ref = dict(oe=y[m].sum() / p[m].sum(), log_oe=np.log(y[m].sum() / p[m].sum()),
                   brier=np.mean((y[m] - p[m]) ** 2),
                   scaled_brier=1 - np.mean((y[m] - p[m]) ** 2) / np.mean((y[m] - pC[m]) ** 2),
                   auc_m0=roc_auc_score(y[m], p[m]), auc_m0c=roc_auc_score(y[m], pC[m]))
        ref["delta_auc"] = ref["auc_m0"] - ref["auc_m0c"]
        ref["cal_intercept"] = sm.GLM(y[m], np.ones((m.sum(), 1)), offset=lp[m], family=sm.families.Binomial()).fit(tol=1e-12).params[0]
        ref["cal_slope"] = sm.GLM(y[m], sm.add_constant(lp[m]), family=sm.families.Binomial()).fit(tol=1e-12).params[1]
        ref["prs_cal_slope"] = sm.GLM(y[m], sm.add_constant(s[m]), offset=mC[m], family=sm.families.Binomial()).fit(tol=1e-12).params[1]
        for nm, v in ref.items():
            check(f"{nm} {facet}/{lv}", tb[g, MB.index(nm)], v, 1e-6 if "cal" in nm else 1e-7)
    print("[二元性狀] 平手很多的稀疏型分數:AUC 對 sklearn")
    prs_d = np.round(prs * 2) / 2
    dd = L.build_trait_data(base, yb, prs_d, ttype="binary")
    ed = Engine(dd)
    td = ed.compute(np.ones(dd["n"]))["theta"]
    for facet, lv in CHECK_GROUPS[:4]:
        g = gindex(ed, facet, lv)
        m = sub_mask(dd, facet, lv)
        check(f"AUC 有平手 {facet}/{lv}", td[g, MB.index("auc")], roc_auc_score(dd["y"][m], dd["prs"][m]), 1e-10)
    w, _ = L.boot_weights(dd["n"], 7)
    tw = ed.compute(w)["theta"]
    for facet, lv in CHECK_GROUPS[:3]:
        g = gindex(ed, facet, lv)
        m = sub_mask(dd, facet, lv)
        check(f"加權 AUC 有平手 {facet}/{lv}(sklearn sample_weight)", tw[g, MB.index("auc")],
              roc_auc_score(dd["y"][m], dd["prs"][m], sample_weight=w[m]), 1e-10)
    print("[二元性狀] 次數權重 vs 實際展開重抽")
    for b_ in range(2):
        w, idx = L.boot_weights(db["n"], b_)
        r1 = eb.compute(w)
        e2 = Engine(L.subset_data(db, np.sort(idx)), plan=eb.plan)
        r2 = e2.compute(np.ones(len(idx)))
        check(f"重抽 {b_}:全部指標(加權 vs 展開)", r1["theta"], r2["theta"], 1e-6)
        check(f"重抽 {b_}:風險十分位(加權 vs 展開)", r1["dec"], r2["dec"], 1e-8)

    print("[推論] Wald 與同步區間")
    rr = np.random.default_rng(5)
    S = np.array([[1.0, 0.3, 0.1], [0.3, 2.0, 0.2], [0.1, 0.2, 1.5]]) * 1e-4
    th = np.array([0.10, 0.12, 0.11])
    reps = rr.multivariate_normal(th, S, size=20000)
    wt = I.wald_test(th, reps)
    A = np.array([[1, 0, -1], [0, 1, -1.0]])
    Sh = np.cov(reps.T)
    dv = A @ th
    Tm = dv @ np.linalg.inv(A @ Sh @ A.T) @ dv
    check("Wald T(滿秩,對照直接反矩陣)", wt["T"], Tm, 1e-8)
    check("Wald p", wt["p"], chi2.sf(Tm, 2), 1e-12)
    # 秩不足:第三組 = 第一組
    reps2 = reps.copy(); reps2[:, 2] = reps2[:, 0]
    wt2 = I.wald_test(np.array([0.10, 0.12, 0.10]), reps2)
    check("秩不足時自由度 = 秩", wt2["df"], 1, 0)
    # 同步區間:多元常態下的聯合涵蓋率
    cover = []
    for it in range(300):
        est = rr.multivariate_normal(th, S)
        bs = rr.multivariate_normal(est, S, size=1000)
        si = I.simultaneous(est, bs)
        cover.append(np.all((si["lo"] <= th) & (th <= si["hi"])))
    rows.append(dict(check="同步 95% 區間的聯合涵蓋率(模擬 300 次;預期約 0.95)", n_values=300,
                     max_abs_diff=float(np.mean(cover)), tol=np.nan, passed=bool(abs(np.mean(cover) - 0.95) < 0.04)))
    print(f"  同步區間聯合涵蓋率 = {np.mean(cover):.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8", lineterminator="\n")
    print(f"共 {len(df)} 項,未通過 {int((~df.passed).sum())} 項;{time.time() - t0:.0f}s;寫出 {OUT}")


if __name__ == "__main__":
    main()
