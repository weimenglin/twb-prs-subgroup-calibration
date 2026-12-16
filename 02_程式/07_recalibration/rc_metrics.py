#!/usr/bin/env python3
"""指標與評估個案的成對 bootstrap(計畫 8.2、8.4、8.5、9.2 最後一點)。

* 預測值固定,只重抽評估個案(有放回,1,000 次,種子 20261207);所有方法共用同一組重抽權重(成對)。
* 重抽以頻率權重 w_i(第 i 人被抽中的次數)表示;第 0 列為原樣本(w = 1)。
* 子群的「可分析」由呼叫端給定(凍結表或 4.4 規則);D 只在可分析的主要子群上平均,各方法同一組子群。
"""
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.linalg import qr
from rc_common import ALPHA, SEED, N_BOOT, MAIN_FACETS

CHUNK = 50


def boot_weights(n, nrep=N_BOOT, seed=SEED):
    """逐塊產生 (rep 編號陣列, 權重矩陣)。第一塊的第 0 列為原樣本。"""
    rng = np.random.default_rng(seed)
    first = True
    r0 = 0
    while r0 <= nrep:
        m = min(CHUNK, nrep + 1 - r0)
        W = np.empty((m, n))
        for i in range(m):
            if first and i == 0:
                W[i] = 1.0
            else:
                W[i] = np.bincount(rng.integers(0, n, n), minlength=n)
        first = False
        yield np.arange(r0, r0 + m), W
        r0 += m


def make_groups(labels):
    """labels: dict 面向欄 → 陣列。回傳 [(面向, 子群, idx)],第一個為全體。"""
    n = len(next(iter(labels.values())))
    g = [("全體", "全體", np.arange(n))]
    for facet, col, levels in MAIN_FACETS:
        v = labels[col]
        for l in levels:
            g.append((facet, l, np.flatnonzero(v == l)))
    return g


# ------------------------------------------------------------------ 每人的量
def quant_units(y, lo, hi, mu=None):
    cov = ((y >= lo) & (y <= hi)).astype(float)
    width = hi - lo
    isc = width + (2 / ALPHA) * np.clip(lo - y, 0, None) + (2 / ALPHA) * np.clip(y - hi, 0, None)
    bias = (y - mu) if mu is not None else np.full(len(y), np.nan)
    return cov, width, isc, bias


def _wlogit_slope(y, lp, W, init=None, iters=25):
    """對每一列權重各擬合 y ~ a + b·lp(頻率權重);向量化於重抽次數。回傳 (a, b, ok)。"""
    R = W.shape[0]
    a = np.zeros(R) if init is None else np.full(R, init[0])
    b = np.ones(R) if init is None else np.full(R, init[1])
    ok = np.ones(R, bool)
    lp2 = lp * lp
    for _ in range(iters):
        p = np.multiply.outer(b, lp)
        p += a[:, None]
        expit(p, out=p)
        r = y[None, :] - p
        r *= W
        v = 1 - p
        v *= p
        v *= W
        g0, g1 = r.sum(1), r @ lp
        h00, h01, h11 = v.sum(1), v @ lp, v @ lp2
        det = h00 * h11 - h01 ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            da = (h11 * g0 - h01 * g1) / det
            db = (-h01 * g0 + h00 * g1) / det
        bad = ~np.isfinite(da) | ~np.isfinite(db)
        da[bad] = 0
        db[bad] = 0
        ok &= ~bad
        a, b = a + da, b + db
        if np.nanmax(np.abs(np.r_[da, db])) < 1e-9:
            break
    ok &= np.isfinite(a) & np.isfinite(b) & (np.abs(b) < 1e3)
    return a, b, ok


def _wauc(score, y, W):
    """加權 Mann–Whitney AUC(同值算 0.5);向量化於重抽次數。"""
    o = np.argsort(score, kind="mergesort")
    s, yy, Ws = score[o], y[o], W[:, o]
    starts = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]
    cw = np.add.reduceat(Ws * yy[None, :], starts, axis=1)
    kw = np.add.reduceat(Ws * (1 - yy)[None, :], starts, axis=1)
    below = np.cumsum(kw, axis=1) - kw
    num = (cw * (below + 0.5 * kw)).sum(1)
    den = cw.sum(1) * kw.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / den


def _indep_cols(X):
    """以樞軸 QR 去掉共線欄(如女性子群中 年齡×女性 = 年齡)與常數欄(截距在第 0 欄,保留)。"""
    Xc = X.copy()
    Xc[:, 1:] = Xc[:, 1:] - Xc[:, 1:].mean(0)
    sd = Xc.std(0)
    keep = np.r_[True, sd[1:] > 0]
    Xk = Xc[:, keep]
    sdk = Xk.std(0)
    sdk[0] = 1
    Q, R, piv = qr(Xk / sdk, mode="economic", pivoting=True)
    d = np.abs(np.diag(R))
    rank = int((d > d[0] * 1e-9).sum())
    cols = np.flatnonzero(keep)[np.sort(piv[:rank])]
    if 0 not in cols:
        cols = np.r_[0, cols]
    return np.sort(cols)


def _wr2(Xg, y, W):
    """加權 OLS 的 R²(每列權重各一)。以交叉乘積一次 GEMM 取得 X'WX、X'Wy、y'Wy。"""
    n, p = Xg.shape
    mu = Xg.mean(0)
    mu[0] = 0
    Xs = Xg - mu
    sd = Xs.std(0)
    sd[0] = 1
    Xs = Xs / sd
    yc = (y - y.mean()) / (y.std() + 1e-300)
    iu = np.triu_indices(p)
    P = np.column_stack([Xs[:, iu[0]] * Xs[:, iu[1]], Xs * yc[:, None], yc * yc])
    S = W @ P
    R = W.shape[0]
    out = np.empty(R)
    m = len(iu[0])
    for r in range(R):
        A = np.zeros((p, p))
        A[iu] = S[r, :m]
        A = A + A.T - np.diag(np.diag(A))
        bvec = S[r, m:m + p]
        yy = S[r, -1]
        sw = A[0, 0]
        ybar = bvec[0] / sw
        tss = yy - sw * ybar ** 2
        try:
            beta = np.linalg.solve(A, bvec)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(A, bvec, rcond=None)[0]
        rss = yy - beta @ bvec
        out[r] = 1 - rss / tss if tss > 0 else np.nan
    return out


# ------------------------------------------------------------------ 主函式
def evaluate(kind, y, preds, groups, analyzable, extra=None, nrep=N_BOOT, seed=SEED):
    """
    kind: quant / binary。y: 評估個案結局。preds: {方法: dict}——數量 dict(lo, hi, mu 或 None);二元 dict(lp)。
    groups: make_groups 的輸出。analyzable: {(面向, 子群): bool}(主要子群)。
    extra(可選,8.5 的準確度):數量 dict(Xc, z, sse_m0, sse_m0_noprs) ;二元 dict(z)。
    回傳 (subgroup_df, compare_df)。
    """
    methods = list(preds)
    n = len(y)
    G = len(groups)
    # 每人的量,欄位依方法排列
    if kind == "quant":
        qn = ["cov", "width", "is", "bias"]
        cols = [np.ones(n)]
        for m in methods:
            u = quant_units(y, preds[m]["lo"], preds[m]["hi"], preds[m].get("mu"))
            cols += [np.nan_to_num(c, nan=0.0) for c in u]
        has_mu = {m: preds[m].get("mu") is not None for m in methods}
        has_nan = {m: bool(np.any(~np.isfinite(preds[m]["lo"]))) for m in methods}
    else:
        qn = ["exp"]
        cols = [np.ones(n), y]
        for m in methods:
            cols.append(np.nan_to_num(expit(preds[m]["lp"]), nan=0.0))
        has_nan = {m: bool(np.any(~np.isfinite(preds[m]["lp"]))) for m in methods}
    if extra is not None and kind == "quant":
        cols += [extra["sse_m0"], extra["sse_m0_noprs"], y, y * y]
    Q = np.column_stack(cols)
    K = Q.shape[1]
    sums = np.empty((nrep + 1, G, K))
    slopes = {m: np.full((nrep + 1, G), np.nan) for m in methods} if kind == "binary" else None
    acc = np.full((nrep + 1, G), np.nan) if extra is not None else None
    # 群組的共變項設計(8.5 準確度 E1)
    if extra is not None and kind == "quant":
        des = []
        for (_, _, idx) in groups:
            Xg = extra["Xc"][idx]
            c0 = _indep_cols(Xg)
            des.append((Xg[:, c0], np.column_stack([Xg[:, c0], extra["z"][idx]])))
    init = {}
    if kind == "binary":
        for m in methods:
            for gi, (_, _, idx) in enumerate(groups):
                if len(idx) and not has_nan[m]:
                    a, b, ok = _wlogit_slope(y[idx], preds[m]["lp"][idx], np.ones((1, len(idx))))
                    init[(m, gi)] = (a[0], b[0]) if ok[0] else (0.0, 1.0)
    for reps, W in boot_weights(n, nrep, seed):
        for gi, (_, _, idx) in enumerate(groups):
            if len(idx) == 0:
                sums[reps, gi] = 0
                continue
            Wg = W[:, idx]
            sums[reps, gi] = Wg @ Q[idx]
            if kind == "binary":
                for m in methods:
                    if has_nan[m]:
                        continue
                    a, b, ok = _wlogit_slope(y[idx], preds[m]["lp"][idx], Wg, init.get((m, gi)))
                    slopes[m][reps, gi] = np.where(ok, b, np.nan)
                if extra is not None:
                    acc[reps, gi] = _wauc(extra["z"][idx], y[idx], Wg)
            elif extra is not None:
                X0, X1 = des[gi]
                acc[reps, gi] = _wr2(X1, y[idx], Wg) - _wr2(X0, y[idx], Wg)
    # ---------------- 子群層級的值
    N = sums[:, :, 0]
    stat = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for j, m in enumerate(methods):
            if kind == "quant":
                base = 1 + 4 * j
                for k, nm in enumerate(qn):
                    v = sums[:, :, base + k] / N
                    if nm == "bias" and not has_mu[m]:
                        v = np.full_like(v, np.nan)
                    if has_nan[m]:
                        v = np.full_like(v, np.nan)
                    stat[(m, nm)] = v
                stat[(m, "cov−0.90")] = stat[(m, "cov")] - 0.90       # 不取絕對值(lead 補充 3a)
            else:
                O = sums[:, :, 1]
                E = sums[:, :, 2 + j]
                oe = O / E
                if has_nan[m]:
                    oe = np.full_like(oe, np.nan)
                stat[(m, "oe")] = oe
                stat[(m, "log_oe")] = np.log(oe)
                stat[(m, "slope")] = slopes[m]
        if extra is not None and kind == "quant":
            b = 1 + 4 * len(methods)
            stat[("acc", "oos_incr_r2")] = 1 - sums[:, :, b] / sums[:, :, b + 1]
            stat[("acc", "incr_r2_E1")] = acc
        elif extra is not None:
            stat[("acc", "auc_E3")] = acc

    def ci(a):
        a = a[1:]
        ok = np.isfinite(a)
        nv = ok.sum(0)
        lo = np.array([np.percentile(a[ok[:, g], g], 2.5) if nv[g] > 1 else np.nan for g in range(a.shape[1])])
        hi = np.array([np.percentile(a[ok[:, g], g], 97.5) if nv[g] > 1 else np.nan for g in range(a.shape[1])])
        return lo, hi, nv

    rows = []
    cases = sums[0, :, 1] if kind == "binary" else None
    for (m, nm), arr in stat.items():
        lo, hi, nv = ci(arr)
        for gi, (facet, lev, idx) in enumerate(groups):
            r = dict(方法=m, 指標=nm, 面向=facet, 子群=lev, n=int(N[0, gi]),
                     病例數=int(cases[gi]) if kind == "binary" else None,
                     可分析=True if facet == "全體" else bool(analyzable.get((facet, lev), False)),
                     估計值=arr[0, gi], CI下界=lo[gi], CI上界=hi[gi], 有效重抽數=int(nv[gi]))
            rows.append(r)
    sub = pd.DataFrame(rows)
    # ---------------- D 與比較
    main_g = [gi for gi, (f, l, _) in enumerate(groups) if f != "全體" and analyzable.get((f, l), False)]
    comp_rows = []
    if kind == "quant":
        key, ideal = "cov", 0.90
        Dfun = lambda m: np.mean(np.abs(stat[(m, key)][:, main_g] - ideal), axis=1)
    else:
        key, ideal = "log_oe", 0.0
        Dfun = lambda m: np.mean(np.abs(stat[(m, key)][:, main_g] - ideal), axis=1)
    rngfun = lambda m: np.max(stat[(m, key)][:, main_g], axis=1) - np.min(stat[(m, key)][:, main_g], axis=1)
    summ = {}
    for m in methods:
        if main_g:
            summ[(m, "D")] = Dfun(m)
            summ[(m, "全距")] = rngfun(m)
        if kind == "quant":
            summ[(m, "平均區間寬度(全體)")] = stat[(m, "width")][:, 0]
            summ[(m, "平均區間評分(全體)")] = stat[(m, "is")][:, 0]
    pairs = [(m, "B0") for m in methods if m != "B0"]
    pairs += [(a, b) for a in ("R1", "R2") for b in ("B1", "B2") if a in methods and b in methods]
    names = sorted({s for (_, s) in summ}, key=["D", "全距", "平均區間寬度(全體)", "平均區間評分(全體)"].index)
    for s in names:
        for m in methods:
            a = summ[(m, s)]
            lo, hi, nv = ci(a[:, None])
            comp_rows.append(dict(量=s, 比較=m, 估計值=a[0], CI下界=lo[0], CI上界=hi[0], 有效重抽數=int(nv[0]),
                                  **{"boot_mean−點估計": np.nanmean(a[1:]) - a[0]}))
        for a_, b_ in pairs:
            dlt = summ[(a_, s)] - summ[(b_, s)]
            lo, hi, nv = ci(dlt[:, None])
            comp_rows.append(dict(量=s, 比較=f"{a_} − {b_}", 估計值=dlt[0], CI下界=lo[0], CI上界=hi[0],
                                  有效重抽數=int(nv[0]), **{"boot_mean−點估計": np.nanmean(dlt[1:]) - dlt[0]}))
    comp = pd.DataFrame(comp_rows)
    comp["D 所用子群數"] = len(main_g)
    comp["D 所用子群"] = ";".join(f"{groups[g][0]}:{groups[g][1]}" for g in main_g)
    return sub, comp
