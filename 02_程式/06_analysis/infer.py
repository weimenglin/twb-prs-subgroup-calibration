#!/usr/bin/env python3
"""9.1–9.2 的推論:百分位信賴區間、bootstrap 共變異的 Wald 異質性檢定、相對全距 RR、
中心化 bootstrap max-|t| 同步信賴區間。輸入都是彙總層級的重抽值矩陣(重抽 × 子群)。"""
import numpy as np
from scipy.stats import chi2

EIG_RTOL = 1e-10          # 廣義逆:特徵值 ≤ 最大特徵值 × 1e-10 視為 0,自由度 = 其餘個數


def pct_ci(reps, level=0.95):
    r = np.asarray(reps, float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return np.nan, np.nan, 0
    a = (1 - level) / 2
    return float(np.percentile(r, 100 * a)), float(np.percentile(r, 100 * (1 - a))), len(r)


def ok_rows(reps):
    return np.all(np.isfinite(reps), axis=1)


def wald_test(theta, reps, fail_max=0.05):
    """H0:k 個子群相等。T = (Aθ)ᵀ(AΣAᵀ)⁺(Aθ),A 為 (k−1)×k 對比(θ_j − θ_k),Σ 為 bootstrap 共變異。
    超過 fail_max 的重抽無法計算 → 無法檢定(p = 1)。"""
    theta = np.asarray(theta, float)
    reps = np.asarray(reps, float)
    k = len(theta)
    B = reps.shape[0]
    ok = ok_rows(reps)
    n_fail = int(B - ok.sum())
    fail = n_fail / B
    res = dict(k=k, n_boot_ok=int(ok.sum()), n_boot_fail=n_fail, fail_frac=float(fail), T=np.nan, df=np.nan, p=np.nan,
               status="")
    if k < 2:
        res["status"] = "不檢定(可分析子群 <2)"
        return res
    # 以失敗的整數次數判斷(Codex 第二次審查 5a):恰好 5%(例如 1,000 次中 50 次)不算超過;
    # 舊寫法 1 − ok/B > 0.05 在恰好 5% 時因浮點誤差(0.050000000000000044)會誤判
    if n_fail * 100 > round(fail_max * 100) * B:
        res.update(status="無法檢定(>5% 重抽無法計算)", p=1.0)
        return res
    S = np.cov(reps[ok].T, ddof=1)
    A = np.hstack([np.eye(k - 1), -np.ones((k - 1, 1))])
    V = A @ S @ A.T
    V = (V + V.T) / 2
    ev, U = np.linalg.eigh(V)
    keep = ev > EIG_RTOL * max(ev.max(), 0)
    if ev.max() <= 0 or keep.sum() == 0:
        res.update(status="無法檢定(共變異為零)", p=1.0)
        return res
    d = A @ theta
    u = U[:, keep].T @ d
    T = float(np.sum(u ** 2 / ev[keep]))
    df = int(keep.sum())
    res.update(T=T, df=df, p=float(chi2.sf(T, df)), status="已檢定" if df == k - 1 else f"已檢定(秩不足,自由度 {df})")
    return res


def simultaneous(est, reps, level=0.95):
    """中心化 bootstrap max-|t|:t*_b = max_c |θ*_bc − θ̂_c| / se_c,臨界值取其 95% 分位數。
    se_c = bootstrap 標準差。se 為 0 的對比不納入最大值,其區間退化為點估計。"""
    est = np.asarray(est, float)
    reps = np.asarray(reps, float)
    ok = ok_rows(reps) & np.all(np.isfinite(est))
    if ok.sum() < 2:
        nan = np.full(len(est), np.nan)
        return dict(se=nan, crit=np.nan, lo=nan, hi=nan, n_boot_ok=int(ok.sum()))
    R = reps[ok]
    se = R.std(axis=0, ddof=1)
    pos = se > 0
    t = np.max(np.abs(R[:, pos] - est[pos]) / se[pos], axis=1) if pos.any() else np.zeros(len(R))
    crit = float(np.percentile(t, 100 * level))
    return dict(se=se, crit=crit, lo=est - crit * se, hi=est + crit * se, n_boot_ok=int(ok.sum()))


def rel_range(theta, overall):
    """相對全距 RR = (最大子群值 − 最小子群值) / 全體值。theta 可為 (k,) 或 (B, k)。"""
    theta = np.asarray(theta, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.max(theta, axis=-1) - np.min(theta, axis=-1)) / np.asarray(overall, float)


def pairs(k):
    return [(i, j) for i in range(k) for j in range(i + 1, k)]
