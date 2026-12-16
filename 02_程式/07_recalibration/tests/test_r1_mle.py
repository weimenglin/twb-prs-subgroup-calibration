#!/usr/bin/env python3
"""R1(與 B2 共用的)最大概似實作的驗證。全部使用模擬資料,不讀任何 TWB 資料。

A. 參數回復:已知參數產生資料(n = 80,000,與一個外層訓練部分同量級),重複 200 次,
   報告每個參數的偏差、相對偏差、經驗標準差、平均標準誤、95% Wald 區間覆蓋率。數量與二元各一。
B. 與獨立實作比對:
   B1 退化情形(無情境項):數量 → statsmodels OLS(y − m_C ~ 1 + s);二元 → statsmodels GLM(Binomial, offset=m_C)。
   B2 二元完整 R1 → statsmodels GLM(同一模型,含交互作用與 offset)。
   B3 數量完整 R1(異質變異)→ scipy.optimize.minimize(BFGS)直接最小化負對數概似;標準誤 → statsmodels 數值 Hessian。
C. 收斂失敗:強制 max_iter=1、完全分離;確認旗標與原因被記錄,且管線中該折預測設為缺失並註記。
輸出:03_中間結果/recal_dev/SYNTH_r1_validation_{recovery,compare,convergence}.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from rc_common import out_dir, write_csv  # noqa: E402
import rc_models as RM  # noqa: E402

OD = out_dir("recal", True)
XN = ["age_c", "female", "edu_2", "edu_3", "edu_4", "PC1_c", "PC2_c", "chip"]
TRUE_Q = dict(a0=0.2, a=np.array([0.3, -0.5, 0.1, 0.15, 0.2, 0.05, 0.0, -0.1]),
              b0=1.0, b=np.array([0.15, -0.10, 0.0, 0.05, 0.05, 0.10, 0.0, 0.0]),
              g0=np.log(25.0), g=np.array([0.25, 0.2, -0.3, -0.3, -0.3, 0.0, 0.05, 0.0]))
TRUE_B = dict(a0=-0.1, a=np.array([0.2, -0.3, -0.1, -0.2, -0.25, 0.05, 0.0, 0.05]),
              b0=1.0, b=np.array([0.3, -0.25, 0.0, -0.1, -0.1, 0.0, 0.0, 0.0]))


def gen_x(rng, n):
    edu = rng.choice(4, size=n, p=[0.11, 0.28, 0.49, 0.12])
    X = np.column_stack([rng.standard_normal(n), rng.random(n) < 0.62, edu == 1, edu == 2, edu == 3,
                         rng.standard_normal(n), rng.standard_normal(n), rng.random(n) < 0.78]).astype(float)
    return X


def sim(kind, seed, n=80000):
    rng = np.random.default_rng(seed)
    X = gen_x(rng, n)
    if kind == "quant":
        mC = 160 + 5 * rng.standard_normal(n)
        s = 3.0 * rng.standard_normal(n)
        T = TRUE_Q
        mu = mC + T["a0"] + X @ T["a"] + (T["b0"] + X @ T["b"]) * s
        sd = np.exp(0.5 * (T["g0"] + X @ T["g"]))
        y = mu + sd * rng.standard_normal(n)
    else:
        mC = -2.0 + 0.8 * rng.standard_normal(n)
        s = 0.45 * rng.standard_normal(n)
        T = TRUE_B
        lin = mC + T["a0"] + X @ T["a"] + (T["b0"] + X @ T["b"]) * s
        y = (rng.random(n) < 1 / (1 + np.exp(-lin))).astype(float)
    return y, mC, s, X


def truth_vec(kind):
    T = TRUE_Q if kind == "quant" else TRUE_B
    v = np.r_[T["a0"], T["a"], T["b0"], T["b"]]
    if kind == "quant":
        v = np.r_[v, T["g0"], T["g"]]
    return v


def one_rep(args):
    kind, seed = args
    y, mC, s, X = sim(kind, seed)
    f = RM.R1(kind, XN).fit(y, mC, s, X)
    names, est, se = f.params()
    return names, est, se, f.converged, f.f["n_iter"]


def part_a(R=200):
    rows = []
    for kind in ("quant", "binary"):
        with ProcessPoolExecutor(8) as ex:
            res = list(ex.map(one_rep, [(kind, 1000 + r) for r in range(R)]))
        names = res[0][0]
        E = np.array([r[1] for r in res])
        S = np.array([r[2] for r in res])
        conv = np.array([r[3] for r in res])
        it = np.array([r[4] for r in res])
        tv = truth_vec(kind)
        cover = np.abs(E - tv) <= 1.959964 * S
        for j, nm in enumerate(names):
            rows.append(dict(類型=kind, 參數=nm, 真值=tv[j], 估計平均=E[:, j].mean(), 偏差=E[:, j].mean() - tv[j],
                             偏差的蒙地卡羅標準誤=E[:, j].std(ddof=1) / np.sqrt(R),
                             經驗標準差=E[:, j].std(ddof=1), 平均標準誤=S[:, j].mean(),
                             標準誤比=S[:, j].mean() / E[:, j].std(ddof=1), 覆蓋率95=cover[:, j].mean(),
                             重複次數=R, 收斂次數=int(conv.sum()), 迭代次數中位數=float(np.median(it))))
    df = pd.DataFrame(rows)
    write_csv(df, os.path.join(OD, "SYNTH_r1_validation_recovery.csv"))
    return df


def part_b():
    import statsmodels.api as sm
    from scipy.optimize import minimize
    from statsmodels.tools.numdiff import approx_hess
    rows = []
    # B1 數量退化
    y, mC, s, X = sim("quant", 7)
    n = len(y)
    f = RM.R1("quant", []).fit(y, mC, s, np.zeros((n, 0)))
    o = sm.OLS(y - mC, sm.add_constant(s)).fit()
    rss = float(np.sum(o.resid ** 2))
    rows += [dict(比較="數量退化:a0、b0 對 statsmodels OLS", 最大絕對差=np.max(np.abs(f.f["theta"] - o.params))),
             dict(比較="數量退化:g0 對 log(RSS/n)", 最大絕對差=abs(f.f["gamma"][0] - np.log(rss / n))),
             dict(比較="數量退化:標準誤 對 OLS 標準誤 × sqrt((n−p)/n)(MLE 的 σ² 分母為 n)",
                  最大絕對差=np.max(np.abs(f.f["se"][:2] - o.bse * np.sqrt((n - 2) / n)))),
             dict(比較="數量退化:g0 標準誤 對 sqrt(2/n)", 最大絕對差=abs(f.f["se"][2] - np.sqrt(2 / n)))]
    # B1 二元退化
    y, mC, s, X = sim("binary", 8)
    f = RM.R1("binary", []).fit(y, mC, s, np.zeros((len(y), 0)))
    g = sm.GLM(y, sm.add_constant(s), family=sm.families.Binomial(), offset=mC).fit(tol=1e-12)
    rows += [dict(比較="二元退化:係數 對 statsmodels GLM(offset)", 最大絕對差=np.max(np.abs(f.f["beta"] - g.params))),
             dict(比較="二元退化:標準誤 對 statsmodels GLM", 最大絕對差=np.max(np.abs(f.f["se"] - g.bse)))]
    # B2 二元完整
    f = RM.R1("binary", XN).fit(y, mC, s, X)
    Z = np.column_stack([np.ones(len(s)), X, s, X * s[:, None]])
    g = sm.GLM(y, Z, family=sm.families.Binomial(), offset=mC).fit(tol=1e-12)
    rows += [dict(比較="二元完整 R1:係數 對 statsmodels GLM", 最大絕對差=np.max(np.abs(f.f["beta"] - g.params))),
             dict(比較="二元完整 R1:標準誤 對 statsmodels GLM", 最大絕對差=np.max(np.abs(f.f["se"] - g.bse)))]
    # B3 數量完整:BFGS 與數值 Hessian
    y, mC, s, X = sim("quant", 9, n=20000)
    f = RM.R1("quant", XN).fit(y, mC, s, X)
    Z = np.column_stack([np.ones(len(s)), X, s, X * s[:, None]])
    Wv = np.column_stack([np.ones(len(s)), X])
    p = Z.shape[1]

    def nll(par):
        r = y - mC - Z @ par[:p]
        lv = Wv @ par[p:]
        return 0.5 * np.sum(lv + r * r * np.exp(-lv))

    start = np.r_[np.zeros(p), np.log(np.var(y - mC)), np.zeros(Wv.shape[1] - 1)]
    opt = minimize(nll, start, method="BFGS", options=dict(gtol=1e-6, maxiter=20000))
    est = np.r_[f.f["theta"], f.f["gamma"]]
    H = approx_hess(est, nll)
    se_num = np.sqrt(np.diag(np.linalg.inv(H)))
    rows += [dict(比較="數量完整 R1:參數 對 BFGS(scipy)", 最大絕對差=np.max(np.abs(est - opt.x)),
                  備註=f"負對數概似:本實作 {nll(est):.6f};BFGS {opt.fun:.6f}"),
             dict(比較="數量完整 R1:標準誤 對 數值 Hessian(statsmodels approx_hess)", 最大絕對差=np.max(np.abs(f.f["se"] - se_num)),
                  備註=f"最大相對差 {np.max(np.abs(f.f['se'] / se_num - 1)):.2e}")]
    df = pd.DataFrame(rows)
    write_csv(df, os.path.join(OD, "SYNTH_r1_validation_compare.csv"))
    return df


def part_c():
    rows = []
    y, mC, s, X = sim("quant", 11, n=20000)
    Z = np.column_stack([np.ones(len(s)), X, s, X * s[:, None]])
    f = RM.hetnorm(Z, np.column_stack([np.ones(len(s)), X]), y, offset=mC, max_iter=1)
    rows.append(dict(情境="數量 R1 強制 max_iter=1", 收斂=f["converged"], 原因=f["reason"]))
    rng = np.random.default_rng(3)
    xx = rng.standard_normal(2000)
    yy = (xx > 0).astype(float)
    f = RM.logistic(np.column_stack([np.ones(2000), xx]), yy)
    rows.append(dict(情境="二元完全分離", 收斂=f["converged"], 原因=f["reason"]))
    y, mC, s, X = sim("binary", 12, n=20000)
    f = RM.logistic(np.column_stack([np.ones(len(s)), X, s]), y, offset=mC, max_iter=1)
    rows.append(dict(情境="二元強制 max_iter=1", 收斂=f["converged"], 原因=f["reason"]))
    # 管線層級:強制 R1 失敗,確認該折預測為缺失、有註記
    import rc_pipeline as PL
    import pandas as pd_
    orig = RM.hetnorm
    PL_R1_fit = RM.R1.fit

    def failing_fit(self, y, mC, s, X):
        Z = RM._r1_design(s, X)
        self.f = orig(Z, np.column_stack([np.ones(len(s)), X]), y, offset=mC, max_iter=1)
        self.converged, self.reason = self.f["converged"], self.f["reason"]
        return self

    RM.R1.fit = failing_fit
    try:
        n = 6000
        r = np.random.default_rng(5)
        df = pd_.DataFrame(dict(age=r.integers(30, 70, n).astype(float), female=(r.random(n) < .6).astype(float),
                                chip=np.where(r.random(n) < .8, "TWB2", "TWB1"),
                                edu4=r.choice(["國中以下", "高中職", "大學專科", "研究所以上"], n),
                                **{f"PC{i}": r.standard_normal(n) for i in range(1, 11)}))
        df["sex_age"] = np.where(df.female == 1, "女", "男")
        df["z"] = r.standard_normal(n)
        df["d"] = np.abs(r.standard_normal(n)) + 2
        df["y"] = 100 + 0.2 * df.age + 2 * df.z + r.standard_normal(n) * 5
        df["conf_cal"] = r.random(n) < .2
        fold = r.integers(1, 6, n)
        from rc_common import design_C
        tr, ev = np.flatnonzero(fold != 1), np.flatnonzero(fold == 1)
        preds, params, notes = PL.fit_apply(df, design_C(df), tr, ev, fold[tr], "quant", run_r2=False)
        rows.append(dict(情境="管線:強制 R1 失敗", 收斂=params["R1"]["converged"],
                         原因=params["R1"]["reason"] + ";評估預測全為缺失=" + str(bool(np.all(np.isnan(preds["R1"]["lo"]))))
                         + ";註記=" + "|".join(t[2] for t in notes if t[0] == "R1")))
    finally:
        RM.R1.fit = PL_R1_fit
    df = pd.DataFrame(rows)
    write_csv(df, os.path.join(OD, "SYNTH_r1_validation_convergence.csv"))
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(part_b().to_string())
    print(part_c().to_string())
    a = part_a()
    print(a.round(4).to_string())
