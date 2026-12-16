#!/usr/bin/env python3
"""R2(分位數梯度提升 + CQR)的驗證。全部使用模擬資料,不讀任何 TWB 資料。

A. CQR 細節的單元測試:k = ⌈0.9(n+1)⌉ 的整數運算、k > n 取最大值、L > U 交換、q 為負使下界 > 上界時取中點。
B. 可交換資料的邊際覆蓋率:訓練 10,000、校正 2,500、測試 20,000(為了在合理時間內重複 40 次而縮小;
   完整規模見管線的模擬結局測試),梯度提升用計畫的超參數(GradientBoostingRegressor)。
   理論:E[覆蓋率] ∈ [0.90, 0.90 + 1/(n_cal+1)]。
C. 異質變異:雜訊標準差隨 4 個子群與連續變項改變;比較子群覆蓋率:
   B0 式(OLS ± 1.645 × 單一殘差標準差)對 R2。
輸出:03_中間結果/recal_dev/SYNTH_r2_validation_{unit,coverage}.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from rc_common import out_dir, write_csv, Z90  # noqa: E402
import rc_models as RM  # noqa: E402

OD = out_dir("recal", True)


def part_a():
    rows = []
    for n in (5, 9, 10, 99, 100, 16161):
        k_int = (9 * (n + 1) + 9) // 10
        k_ref = int(np.ceil(round(0.9 * (n + 1), 9)))
        rows.append(dict(測試=f"k 的計算 n={n}", 結果=k_int, 期望=k_ref, 通過=k_int == k_ref))
    L = np.zeros(5); U = np.ones(5); y = np.array([-1, -2, 0.5, 3, 4.0])
    q, info = RM.cqr_q(L, U, y)
    rows.append(dict(測試="k>n(n=5,k=6)取最大值", 結果=f"q={q}, k_gt_n={info['k_gt_n']}", 期望="q=3.0, k_gt_n=True",
                     通過=(q == 3.0) and info["k_gt_n"]))
    y = np.arange(10, dtype=float)
    E_expect = np.maximum(0 - y, y - 1)        # L=0,U=1
    q, info = RM.cqr_q(np.ones(10), np.zeros(10), y)   # 全部 L>U,應交換為 L=0,U=1
    kk = (9 * 11 + 9) // 10                    # n=10 → k=10
    rows.append(dict(測試="校正集 L>U 交換(n=10,k=10)", 結果=f"q={q}, 交換 {info['n_swap_cal']}",
                     期望=f"q={np.sort(E_expect)[kk - 1]}, 交換 10",
                     通過=(q == np.sort(E_expect)[kk - 1]) and info["n_swap_cal"] == 10))
    lo, hi, inf = RM.cqr_apply(np.array([0., 2.]), np.array([1., 1.]), -0.75)
    ok = np.allclose(lo, [0.5, 1.5]) and np.allclose(hi, [0.5, 1.5]) and inf["n_cross_eval"] == 2 and inf["n_swap_eval"] == 1
    rows.append(dict(測試="q 為負且過大 → 取中點、寬度 0;評估 L>U 交換", 結果=f"lo={lo}, hi={hi}, {inf}", 期望="lo=hi=[0.5,1.5]", 通過=ok))
    lo, hi, inf = RM.cqr_apply(np.array([0.]), np.array([4.]), -1.0)
    rows.append(dict(測試="q 為負但不交叉 → [L−q, U+q]", 結果=f"[{lo[0]}, {hi[0]}]", 期望="[1.0, 3.0]",
                     通過=lo[0] == 1.0 and hi[0] == 3.0 and inf["n_cross_eval"] == 0))
    df = pd.DataFrame(rows)
    write_csv(df, os.path.join(OD, "SYNTH_r2_validation_unit.csv"))
    return df


def gen(rng, n):
    p = 19
    X = rng.standard_normal((n, p))
    g = rng.integers(0, 4, n)
    X[:, 0] = g
    mu = 2 * X[:, 1] + np.sin(X[:, 2]) + 0.5 * X[:, 3] * X[:, 4] + 1.5 * (g == 3)
    sd = np.array([0.6, 1.0, 1.5, 2.5])[g] * np.exp(0.25 * X[:, 5])
    return X, mu + sd * rng.standard_normal(n), g


def one_rep(seed):
    rng = np.random.default_rng(seed)
    Xtr, ytr, _ = gen(rng, 10000)
    Xc, yc, _ = gen(rng, 2500)
    Xt, yt, gt = gen(rng, 20000)
    r2 = RM.R2("gbr").fit(Xtr, ytr, Xc, yc)
    lo, hi = r2.predict(Xt)
    cov = (yt >= lo) & (yt <= hi)
    # B0 式:OLS(訓練 + 校正合併,與 B0 用全部訓練資料一致)± 1.645 σ
    Xa = np.column_stack([np.ones(12500), np.r_[Xtr, Xc]])
    b, rss, dfr = RM.ols(Xa, np.r_[ytr, yc])
    m = np.column_stack([np.ones(len(yt)), Xt]) @ b
    s = np.sqrt(rss / dfr)
    cb = (yt >= m - Z90 * s) & (yt <= m + Z90 * s)
    return dict(seed=seed, cov_R2=cov.mean(), cov_B0=cb.mean(), q=r2.q, width_R2=np.mean(hi - lo), width_B0=2 * Z90 * s,
                **{f"R2_g{k}": cov[gt == k].mean() for k in range(4)}, **{f"B0_g{k}": cb[gt == k].mean() for k in range(4)})


def part_bc(R=40, workers=8):
    with ProcessPoolExecutor(workers) as ex:
        res = pd.DataFrame(list(ex.map(one_rep, range(5000, 5000 + R))))
    rows = [dict(項目="R2 邊際覆蓋率(可交換;重複平均)", 值=res.cov_R2.mean(), 重複間標準差=res.cov_R2.std(ddof=1),
                 最小=res.cov_R2.min(), 最大=res.cov_R2.max(), 理論=f"[0.9, {0.9 + 1 / 2501:.5f}]", 重複次數=R),
            dict(項目="B0 式邊際覆蓋率", 值=res.cov_B0.mean(), 重複間標準差=res.cov_B0.std(ddof=1), 最小=res.cov_B0.min(),
                 最大=res.cov_B0.max(), 重複次數=R)]
    for k in range(4):
        rows.append(dict(項目=f"子群 {k}(雜訊尺度 {[0.6, 1.0, 1.5, 2.5][k]}):R2 覆蓋率", 值=res[f"R2_g{k}"].mean(),
                         重複間標準差=res[f"R2_g{k}"].std(ddof=1), 重複次數=R))
        rows.append(dict(項目=f"子群 {k}:B0 式覆蓋率", 值=res[f"B0_g{k}"].mean(), 重複間標準差=res[f"B0_g{k}"].std(ddof=1), 重複次數=R))
    dq_r2 = np.mean([abs(res[f"R2_g{k}"] - 0.9) for k in range(4)], axis=0)
    dq_b0 = np.mean([abs(res[f"B0_g{k}"] - 0.9) for k in range(4)], axis=0)
    rows.append(dict(項目="子群 |覆蓋率 − 0.9| 平均:R2", 值=dq_r2.mean(), 重複間標準差=dq_r2.std(ddof=1), 重複次數=R))
    rows.append(dict(項目="子群 |覆蓋率 − 0.9| 平均:B0 式", 值=dq_b0.mean(), 重複間標準差=dq_b0.std(ddof=1), 重複次數=R))
    rows.append(dict(項目="R2 較 B0 接近 0.9 的重複比例", 值=float(np.mean(dq_r2 < dq_b0)), 重複次數=R))
    rows.append(dict(項目="平均區間寬度:R2 / B0 式", 值=res.width_R2.mean() / res.width_B0.mean(), 重複次數=R))
    df = pd.DataFrame(rows)
    write_csv(df, os.path.join(OD, "SYNTH_r2_validation_coverage.csv"))
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(part_a().to_string())
    print(part_bc(workers=int(os.environ.get("WORKERS", "8"))).round(4).to_string())
