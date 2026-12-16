#!/usr/bin/env python3
"""9.4 互相校正的交互作用模型(次要)。每個「性狀 × 分數」一個模型:

  結局 ~ C + 教育(虛擬變項)+ PC1 四分位(虛擬變項)+ 年齡層(虛擬變項)+ PRS_z
         + PRS_z × (年齡層 + 性別 + 教育 + PC1 四分位 + 晶片)
  C = 年齡、年齡²、性別、年齡×性別、晶片、PC1–PC10(5.3);性別與晶片的主效應已在 C 內。
  參考組:年齡層 <40、教育 國中以下、PC1 Q1、男性、TWB1。教育缺失者(分析母群 22 人)不納入此模型。
  數量性狀:OLS + HC3 穩健共變異;二元性狀:邏輯斯迴歸(模型共變異)。
  每個面向的交互作用項做聯合 Wald 檢定(卡方,自由度 = 該面向的交互作用項數)。

輸出(彙總):03_中間結果/interaction_94/<trait>__<score>__coef.csv(PRS 主效應與全部交互作用項)、
        __wald.csv(各面向的聯合檢定)。用法:interaction_94.py --trait t --score PGS [--synthetic]
"""
import os
import sys
import argparse

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.stats import chi2  # noqa: E402

import an_lib as L  # noqa: E402

FACET_TERMS = {"年齡層": ("age_grp", L.FACETS[2][2]), "性別": ("female", None), "教育程度": ("edu4", L.FACETS[3][2]),
               "PC1 四分位": ("pc1_q", L.FACETS[4][2]), "晶片": ("chip2", None)}


def design(base, prs_z, n_pc=10):
    a = base.age.astype(float).values
    f = base.female.astype(float).values
    chip2 = (base.chip.astype(str).values == "TWB2").astype(float)
    X = {"const": np.ones(len(a)), "age": a, "age2": a * a, "female": f, "age_female": a * f, "chip_twb2": chip2}
    for i in range(1, n_pc + 1):
        X[f"PC{i}"] = base[f"PC{i}"].astype(float).values
    dummies = {}
    for col, levels in (("age_grp", L.FACETS[2][2]), ("edu4", L.FACETS[3][2]), ("pc1_q", L.FACETS[4][2])):
        v = base[col].astype(object).where(base[col].notna(), "").astype(str).values
        dummies[col] = []
        for lv in levels[1:]:
            nm = f"{col}={lv}"
            X[nm] = (v == lv).astype(float)
            dummies[col].append(nm)
    X["PRS_z"] = prs_z
    inter = {}
    for fac, (col, levels) in FACET_TERMS.items():
        terms = dummies[col] if levels is not None else [{"female": "female", "chip2": "chip_twb2"}[col]]
        inter[fac] = []
        for t in terms:
            nm = f"PRS_z×{t}"
            X[nm] = prs_z * X[t]
            inter[fac].append(nm)
    return pd.DataFrame(X), inter


def fit(trait, score, synthetic=False, base=None, y=None, prs_z=None):
    tt = L.trait_type(trait)
    if base is None:
        base = L.read_base([trait])
        sc = L.load_score(score, synthetic=synthetic)
        prs_z = L.standardize_prs(sc, base.geno_id.values)[0].reindex(base.geno_id.values).values
        y = base[trait].astype(float).values
    edu_ok = base.edu4.notna().values
    keep = np.isfinite(y) & np.isfinite(prs_z) & edu_ok
    X, inter = design(base[keep].reset_index(drop=True), prs_z[keep])
    yy = y[keep]
    if tt == "quant":
        res = sm.OLS(yy, X).fit(cov_type="HC3")
        cov_type = "HC3"
    else:
        res = sm.Logit(yy, X).fit(disp=0, maxiter=200, method="newton")
        cov_type = "模型(邏輯斯)"
    V = res.cov_params()
    coef = []
    for nm in ["PRS_z"] + [t for v in inter.values() for t in v]:
        coef.append(dict(term=nm, coef=res.params[nm], se=res.bse[nm], z=res.tvalues[nm], p=res.pvalues[nm]))
    wald = []
    for fac, terms in inter.items():
        b = res.params[terms].values
        Vs = V.loc[terms, terms].values
        T = float(b @ np.linalg.solve(Vs, b))
        wald.append(dict(facet=fac, df=len(terms), chi2=T, p=float(chi2.sf(T, len(terms))), terms="、".join(terms)))
    head = dict(trait=trait, score=score, ttype=tt, n=int(keep.sum()), cov_type=cov_type,
                converged=bool(getattr(res, "mle_retvals", {"converged": True}).get("converged", True)) if tt == "binary" else True)
    return (pd.DataFrame(coef).assign(**head), pd.DataFrame(wald).assign(**head))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trait", required=True)
    ap.add_argument("--score", required=True)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    out = os.path.join(L.C.MID, "interaction_94")
    os.makedirs(out, exist_ok=True)
    pre = (L.SYNTH_PREFIX if a.synthetic else "") + f"{a.trait}__{a.score}"
    coef, wald = fit(a.trait, a.score, a.synthetic)
    coef.to_csv(os.path.join(out, pre + "__coef.csv"), index=False, encoding="utf-8", lineterminator="\n")
    wald.to_csv(os.path.join(out, pre + "__wald.csv"), index=False, encoding="utf-8", lineterminator="\n")
    print(wald[["facet", "df", "chi2", "p"]].to_string())


if __name__ == "__main__":
    main()
