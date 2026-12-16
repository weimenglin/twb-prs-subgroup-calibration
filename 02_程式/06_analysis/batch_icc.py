#!/usr/bin/env python3
"""10.9 批次(探索性):晶片內以實驗批次為隨機效應,估計 PRS_z 與 M0 殘差的批次間變異比例(ICC)。

模型(每個晶片分開):值 ~ 年齡 + 性別 + 收案期(虛擬變項) + (1 | 批次),只納入人數 ≥ 100 的批次。
方法:statsmodels MixedLM,REML 估計變異數成分;ICC = σ²_批次 / (σ²_批次 + σ²_殘差)。
另以單因子 ANOVA 動差估計(可為負,不截斷)交叉檢查,並列 icc_anova 與 F 值。
  PRS_z:分析母群(與性狀無關,每個分數一次);M0 殘差:該性狀分析樣本的折外殘差(觀察 − 預測,
  取自主分析的 oof.parquet;二元性狀用 觀察 − 預期風險)。
輸出(彙總):03_中間結果/analysis/batch_icc_10_9.csv。用法:batch_icc.py [--scores ...] [--min-batch 100]
"""
import os
import sys
import argparse
import warnings

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

import an_lib as L  # noqa: E402


def icc(df, min_batch=100):
    """df: 欄 value、age、female、period、batch。回傳 dict。"""
    cnt = df.batch.value_counts()
    keep = cnt[cnt >= min_batch].index
    d = df[df.batch.isin(keep)].copy()
    d["batch"] = d.batch.astype(str)
    d["period"] = d.period.astype(str)
    form = "value ~ age + female" + (" + C(period)" if d.period.nunique() > 1 else "")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = smf.mixedlm(form, d, groups=d["batch"]).fit(reml=True)   # 預設優化器序列;只用 lbfgs 會卡在邊界 0(已檢查)
    vb = float(m.cov_re.iloc[0, 0])
    ve = float(m.scale)
    # 交叉檢查:動差(單因子 ANOVA)估計——先以 OLS 去掉固定效應,再算批次間/批次內均方
    r = smf.ols(form, d).fit().resid.values
    g = pd.factorize(d.batch)[0]
    k = g.max() + 1
    ni = np.bincount(g)
    mi = np.bincount(g, weights=r) / ni
    N = len(r)
    msb = np.sum(ni * (mi - r.mean()) ** 2) / (k - 1)
    msw = np.sum((r - mi[g]) ** 2) / (N - k)
    n0 = (N - np.sum(ni ** 2) / N) / (k - 1)
    vb_a = (msb - msw) / n0
    return dict(n=len(d), n_batches=len(keep), n_batches_excluded_lt_min=int((cnt < min_batch).sum()),
                var_batch=vb, var_resid=ve, icc=vb / (vb + ve), converged=bool(m.converged),
                icc_anova=vb_a / (vb_a + msw), anova_F=msb / msw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="")
    ap.add_argument("--min-batch", type=int, default=100)
    a = ap.parse_args()
    sel = L.selected_scores()
    if a.scores:
        sel = sel[sel.pgs_id.isin(a.scores.split(","))]
    base = L.read_base(extra=["batch", "period"])
    rows = []
    for _, r in sel.iterrows():
        try:
            s = L.load_score(r.pgs_id)
        except FileNotFoundError:
            continue
        z, _, _ = L.standardize_prs(s, base.geno_id.values)
        z = z.reindex(base.geno_id.values).values
        oof_p = os.path.join(L.DER_REAL, f"{r.trait_key}__{r.pgs_id}__oof.parquet")
        res = None
        if os.path.exists(oof_p):
            o = pd.read_parquet(oof_p)
            y = pd.read_parquet(L.BASE_PARQUET, columns=["geno_id", r.trait_key]).set_index("geno_id")[r.trait_key]
            pred = o["yhat"] if "yhat" in o else o["p"]
            res = pd.Series(y.reindex(o.geno_id.values).values - pred.values, index=o.geno_id.values)
        for ch in ("TWB1", "TWB2"):
            m = (base.chip.astype(str) == ch).values
            df = pd.DataFrame(dict(value=z[m], age=base.age.values[m].astype(float), female=base.female.values[m].astype(float),
                                   period=base.period.astype(str).values[m], batch=base.batch.astype(str).values[m]))
            rows.append(dict(trait=r.trait_key, score=r.pgs_id, category=r.category, chip=ch, value="PRS_z",
                             **icc(df, a.min_batch)))
            if res is not None:
                rv = res.reindex(base.geno_id.values[m]).values
                ok = np.isfinite(rv)
                df2 = df[ok].copy()
                df2["value"] = rv[ok]
                rows.append(dict(trait=r.trait_key, score=r.pgs_id, category=r.category, chip=ch, value="M0 折外殘差",
                                 **icc(df2, a.min_batch)))
    out = pd.DataFrame(rows)
    out["method"] = "statsmodels MixedLM(REML),固定效應:年齡、性別、收案期;隨機截距:批次"
    out.to_csv(os.path.join(L.OUT_REAL, "batch_icc_10_9.csv"), index=False, encoding="utf-8", lineterminator="\n")
    print(out[["trait", "score", "chip", "value", "n", "n_batches", "icc"]].round(5).to_string())


if __name__ == "__main__":
    main()
