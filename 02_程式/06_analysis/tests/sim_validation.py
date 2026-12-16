#!/usr/bin/env python3
"""合成資料的真值回復與檢定的名目水準(驗證 2)。資料:分析母群的真實共變項、子群與折別 + 模擬的性狀與 PRS。

子命令:
  null   --ttype quant|binary --reps R --n N --nboot B --workers K
         無子群差異(性狀只與 PRS 有關,效應與殘差變異各子群相同)。對每個資料集執行完整流程,
         彙總每個 面向 × 指標 的 Wald 異質性檢定拒絕率(名目 5%),以及同步區間(各子群值、成對差值)對真值的聯合涵蓋率。
  truthq --nboot B --workers K   數量性狀:女性的 PRS 效應減半、≥60 歲的殘差標準差較大。以解析真值比對估計值與 CI。
  truthb --nboot B --workers K   二元性狀:國中以下的基線勝算較高(O/E 應 > 1)、≥60 歲的 PRS 效應加倍(校準斜率應 > 1)。
輸出到 03_中間結果/analysis_dev/(SYNTH_sim_*.csv,彙總層級)。
"""
import os
import sys
import time
import argparse

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from scipy.stats import norm

import an_lib as L
import report as RP
from engine import Engine
import run_main as RM

OUT = L.OUT_DEV
_G = {}


def analyze(d, nboot, workers=1):
    eng = Engine(d)
    pt = eng.compute(np.ones(d["n"]), point=True)
    reps, dreps, _ = RM.run_bootstrap(eng, nboot, workers)
    info = dict(trait=d["trait"], score="SIM", synthetic=True, dec_bin=pt["dec_bin"])
    est, het, sim, dec = RP.build_tables(eng, pt["theta"], reps, pt["dec"], dreps, info)
    return eng, pt, reps, est, het, sim


# ------------------------------------------------------------------ 無差異(名目水準)
NULL_TRUTH = {"quant": {"inc_r2": 0.25 / 1.25, "beta_prs": 0.5, "cov90": None, "cov50": None, "cov95": None,
                        "mean_bias": 0.0, "prs_cal_slope": 1.0},
              "binary": {"log_oe": 0.0, "cal_slope": 1.0, "cal_intercept": 0.0, "prs_cal_slope": 1.0, "log_or": 0.5}}


def _null_one(r):
    base, tt, n, nboot = _G["base"], _G["tt"], _G["n"], _G["nboot"]
    rng = np.random.default_rng([L.C.SEED, 777, r])
    sub = np.sort(rng.choice(len(base), size=n, replace=False))
    b = base.iloc[sub].reset_index(drop=True)
    prs = rng.standard_normal(n)
    if tt == "quant":
        y = 0.5 * prs + rng.standard_normal(n)
    else:
        y = (rng.random(n) < 1 / (1 + np.exp(-(-1.5 + 0.5 * prs)))).astype(float)
    d = L.build_trait_data(b, y, prs, trait=f"null{r}", ttype=tt)
    eng, pt, reps, est, het, sim = analyze(d, nboot)
    het = het[het.test_status.str.startswith("已檢定") | het.test_status.str.startswith("無法")].copy()
    het["rep"] = r
    # 同步區間對真值的聯合涵蓋(各子群值),以及成對差值是否都含 0
    cov_rows = []
    truth = dict(NULL_TRUTH[tt])
    if tt == "quant":
        z = 1.645
        truth["cov90"] = 2 * norm.cdf(z) - 1
        truth["cov50"] = 0.5
        truth["cov95"] = 0.95
    for (fa, m), s_ in sim.groupby(["facet", "metric"]):
        v = s_[s_.group == "value"]
        p_ = s_[s_.group == "pair_diff"]
        rec = dict(rep=r, facet=fa, metric=m)
        if m in truth and len(v):
            rec["value_joint_cover"] = bool(np.all((v.lo <= truth[m]) & (truth[m] <= v.hi)))
        if len(p_):
            rec["pair_joint_cover0"] = bool(np.all((p_.lo <= 0) & (0 <= p_.hi)))
        cov_rows.append(rec)
    return het[["rep", "facet", "facet_class", "metric", "k", "df", "p", "test_status"]], pd.DataFrame(cov_rows)


def run_null(a):
    base = L.read_base()
    _G.update(base=base, tt=a.ttype, n=a.n, nboot=a.nboot)
    t0 = time.time()
    import multiprocessing as mp
    with mp.get_context("fork").Pool(a.workers) as pool:
        res = []
        for i, x in enumerate(pool.imap_unordered(_null_one, range(a.reps))):
            res.append(x)
            if (i + 1) % 5 == 0:
                print(f"  null {a.ttype}: {i + 1}/{a.reps}({time.time() - t0:.0f}s)", flush=True)
    H = pd.concat([x[0] for x in res])
    Cv = pd.concat([x[1] for x in res])
    H["reject"] = H.p < 0.05
    by_m = H.groupby(["facet_class", "metric"]).agg(n_tests=("p", "size"), reject_rate=("reject", "mean"),
                                                    n_untestable=("test_status", lambda s: int(s.str.startswith("無法").sum()))).reset_index()
    by_f = H.groupby(["facet", "metric"]).agg(n_tests=("p", "size"), reject_rate=("reject", "mean")).reset_index()
    cv = Cv.groupby("metric").agg(value_joint_cover=("value_joint_cover", "mean"),
                                  pair_joint_cover0=("pair_joint_cover0", "mean"), n=("rep", "size")).reset_index()
    tag = f"SYNTH_sim_null_{a.ttype}"
    by_m.to_csv(os.path.join(OUT, f"{tag}_reject_by_metric.csv"), index=False)
    by_f.to_csv(os.path.join(OUT, f"{tag}_reject_by_facet.csv"), index=False)
    cv.to_csv(os.path.join(OUT, f"{tag}_simul_cover.csv"), index=False)
    H.to_csv(os.path.join(OUT, f"{tag}_all_tests.csv"), index=False)
    print(by_m.to_string())
    print(cv.to_string())
    print(f"全部檢定的拒絕率 = {H.reject.mean():.4f}(n = {len(H)});{time.time() - t0:.0f}s")


# ------------------------------------------------------------------ 埋入差異:數量
def run_truthq(a):
    base = L.read_base()
    n = len(base)
    rng = np.random.default_rng([L.C.SEED, 901])
    prs = rng.standard_normal(n)
    fem = base.female.values.astype(float)
    old = base.age.values >= 60
    gam = np.where(fem == 1, 0.5, 1.0)
    sig = np.where(old, 3.0, 2.0)
    y = gam * prs + sig * rng.standard_normal(n)
    d = L.build_trait_data(base, y, prs, trait="truthq", ttype="quant")
    eng, pt, reps, est, het, sim = analyze(d, a.nboot, a.workers)
    # 解析真值(以樣本的子群組成計算)
    gbar = gam.mean()
    s_hat = np.sqrt(np.mean(sig ** 2 + (gam - gbar) ** 2))
    rows = []
    for g, gr in enumerate(eng.groups):
        code = d["facets"][gr["facet"]]
        lv = [x for x in L.FACETS if x[0] == gr["facet"]][0][2].index(gr["level"])
        m = code == lv
        gs, ss = gam[m], sig[m]
        tr = dict(inc_r2=gs.mean() ** 2 / (np.mean(gs ** 2) + np.mean(ss ** 2)), beta_prs=gs.mean(),
                  cov90=np.mean(2 * norm.cdf(1.645 * s_hat / np.sqrt(ss ** 2 + (gs - gbar) ** 2)) - 1),
                  cov50=np.mean(2 * norm.cdf(L.Z50 * s_hat / np.sqrt(ss ** 2 + (gs - gbar) ** 2)) - 1),
                  prs_cal_slope=gs.mean() / gbar, mean_bias=0.0)
        for k, v in tr.items():
            e = est[(est.facet == gr["facet"]) & (est.subgroup == gr["level"]) & (est.metric == k)].iloc[0]
            rows.append(dict(facet=gr["facet"], subgroup=gr["level"], metric=k, truth=v, estimate=e.estimate,
                             ci_lo=e.ci_lo, ci_hi=e.ci_hi, covered=bool(e.ci_lo <= v <= e.ci_hi) if np.isfinite(e.ci_lo) else None))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "SYNTH_sim_truthq_estimates.csv"), index=False)
    hh = het[het.metric.isin(["inc_r2", "cov90", "prs_cal_slope", "mean_bias", "beta_prs"])][["facet", "metric", "k", "T", "df", "p", "test_status", "RR", "RR_lo", "RR_hi"]]
    hh.to_csv(os.path.join(OUT, "SYNTH_sim_truthq_heterogeneity.csv"), index=False)
    sim.to_csv(os.path.join(OUT, "SYNTH_sim_truthq_simultaneous.csv"), index=False)
    pd.set_option("display.width", 250)
    print(T[T.facet.isin(["全體", "性別", "年齡層", "PC1 四分位"])].to_string())
    print("CI 涵蓋真值的比例:", T.covered.mean(), "(", int(T.covered.sum()), "/", int(T.covered.notna().sum()), ")")
    print(hh[hh.facet.isin(["性別", "年齡層", "教育程度", "PC1 四分位"])].to_string())


# ------------------------------------------------------------------ 埋入校準偏差:二元
def run_truthb(a):
    base = L.read_base()
    n = len(base)
    rng = np.random.default_rng([L.C.SEED, 902])
    prs = rng.standard_normal(n)
    old = base.age.values >= 60
    low_edu = (base.edu4.astype(object) == "國中以下").fillna(False).values.astype(bool)
    beta = np.where(old, 0.8, 0.4)
    eta = -2.0 + beta * prs + 0.5 * low_edu
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    d = L.build_trait_data(base, y, prs, trait="truthb", ttype="binary")
    eng, pt, reps, est, het, sim = analyze(d, a.nboot, a.workers)
    keep = est[est.facet.isin(["全體", "年齡層", "教育程度", "性別"]) &
               est.metric.isin(["oe", "log_oe", "cal_slope", "cal_intercept", "prs_cal_slope", "auc", "log_or"])]
    keep = keep[["facet", "subgroup", "metric", "estimate", "ci_lo", "ci_hi", "status"]]
    keep.to_csv(os.path.join(OUT, "SYNTH_sim_truthb_estimates.csv"), index=False)
    hh = het[het.metric.isin(["log_oe", "cal_slope", "auc", "prs_cal_slope", "log_or"])][["facet", "metric", "k", "T", "df", "p", "test_status"]]
    hh.to_csv(os.path.join(OUT, "SYNTH_sim_truthb_heterogeneity.csv"), index=False)
    sim.to_csv(os.path.join(OUT, "SYNTH_sim_truthb_simultaneous.csv"), index=False)
    pd.set_option("display.width", 250)
    print(keep.to_string())
    print(hh[hh.facet.isin(["性別", "年齡層", "教育程度", "PC1 四分位"])].to_string())
    # 方向檢查
    g = lambda f, s, m: keep[(keep.facet == f) & (keep.subgroup == s) & (keep.metric == m)].iloc[0]  # noqa: E731
    checks = [("國中以下 O/E > 1(CI 下界 > 1)", g("教育程度", "國中以下", "oe").ci_lo > 1),
              ("研究所以上 O/E < 1(CI 上界 < 1)", g("教育程度", "研究所以上", "oe").ci_hi < 1),
              ("≥60 校準斜率 > 1(CI 下界 > 1)", g("年齡層", "≥60", "cal_slope").ci_lo > 1),
              ("<40 校準斜率 < 1(CI 上界 < 1)", g("年齡層", "<40", "cal_slope").ci_hi < 1),
              ("≥60 PRS 校準斜率 > 1", g("年齡層", "≥60", "prs_cal_slope").ci_lo > 1),
              ("≥60 AUC 高於 <40", g("年齡層", "≥60", "auc").estimate > g("年齡層", "<40", "auc").estimate),
              ("≥60 log OR 接近 0.8(CI 含 0.8)", g("年齡層", "≥60", "log_or").ci_lo <= 0.8 <= g("年齡層", "≥60", "log_or").ci_hi),
              ("<40 log OR 接近 0.4(CI 含 0.4)", g("年齡層", "<40", "log_or").ci_lo <= 0.4 <= g("年齡層", "<40", "log_or").ci_hi),
              ("教育 log(O/E) 異質性 p < 0.05", hh[(hh.facet == "教育程度") & (hh.metric == "log_oe")].p.iloc[0] < 0.05),
              ("年齡 校準斜率 異質性 p < 0.05", hh[(hh.facet == "年齡層") & (hh.metric == "cal_slope")].p.iloc[0] < 0.05),
              ("年齡 AUC 異質性 p < 0.05", hh[(hh.facet == "年齡層") & (hh.metric == "auc")].p.iloc[0] < 0.05)]
    C_ = pd.DataFrame(checks, columns=["check", "passed"])
    C_.to_csv(os.path.join(OUT, "SYNTH_sim_truthb_direction_checks.csv"), index=False)
    print(C_.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["null", "truthq", "truthb"])
    ap.add_argument("--ttype", default="quant")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--nboot", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"null": run_null, "truthq": run_truthq, "truthb": run_truthb}[a.cmd](a)


if __name__ == "__main__":
    main()
