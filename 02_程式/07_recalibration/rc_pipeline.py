#!/usr/bin/env python3
"""8.4 的巢狀交叉擬合與 8.5 的切分流程。

fit_apply():給定訓練列 tr、評估列 ev 與訓練列的內層折別,
  1. 內層交叉擬合:對每個內層折 j,以 tr 中其餘內層折擬合 M0,預測 j → 訓練列的 M0 折外預測(m_C, s, lp, σ);
  2. 以 tr 全體重擬 M0,預測 ev → B0;
  3. 情境向量的中心、尺度、教育眾數組、常數移除都由 tr 估計;
  4. B1、B2、R1 在內層折外預測上擬合,套用到 ev 的 B0 預測;
  5. R2:tr 中 conf_cal=False 者訓練、conf_cal=True 者校正,套用到 ev。
ev 的結局從不被讀取(以 _guard 檢查);所有估計量只由 tr 列計算。
"""
import time
import numpy as np
from rc_common import ContextSpec, nonconstant, r2_features, mask_n, C_NAMES
from rc_models import M0, B1, B2, R1, R2, quant_interval


def _params_m0(m):
    return dict(beta=m.beta.copy(), sigma=float(m.sigma) if np.isfinite(m.sigma) else np.nan, keep=m.keep.copy())


def fit_apply(df, Xc, tr, ev, inner, kind, run_r2=True, r2_engine="hgb", timer=None):
    """tr、ev:整數索引陣列(互斥)。inner:與 tr 等長的內層折別。回傳 (preds, params, notes)。
    preds[方法] = dict(數量:mu, sd, lo, hi;二元:lp),長度 = len(ev)。"""
    assert len(np.intersect1d(tr, ev)) == 0, "訓練與評估列重疊"
    y_tr = df.y.values[tr]                     # 只讀訓練列的結局
    z, d, st = df.z.values, df.d.values, df.sex_age.values
    notes, params = [], {}
    t0 = time.perf_counter()
    # ---------- 1. 內層交叉擬合
    n_tr = len(tr)
    imC, is_, ilp, isig = (np.empty(n_tr) for _ in range(4))
    params["M0_inner"] = {}
    for j in sorted(set(inner)):
        a, b = inner != j, inner == j
        keep = nonconstant(Xc, tr[a])
        m = M0(kind).fit(Xc[tr[a]], z[tr[a]], y_tr[a], keep)
        if not m.converged:
            notes.append(("M0 內層", f"內層折 {j}", f"M0 不收斂:{m.reason}"))
        imC[b], is_[b], ilp[b] = m.predict(Xc[tr[b]], z[tr[b]])
        isig[b] = m.sigma
        params["M0_inner"][j] = _params_m0(m)
    # ---------- 2. M0(tr 全體)→ B0
    keep = nonconstant(Xc, tr)
    dropped = [i for i, k in enumerate(keep) if not k]
    if dropped:
        notes.append(("M0", "", f"訓練部分為常數而移除的共變項:{','.join(C_NAMES[i] for i in dropped)}"))
    m0 = M0(kind).fit(Xc[tr], z[tr], y_tr, keep)
    if not m0.converged:
        notes.append(("M0", "", f"M0 不收斂:{m0.reason}"))
    params["M0"] = _params_m0(m0)
    emC, es, elp = m0.predict(Xc[ev], z[ev])
    preds = {}
    if kind == "quant":
        sd0 = np.full(len(ev), m0.sigma)
        lo, hi = quant_interval(elp, sd0)
        preds["B0"] = dict(mu=elp, sd=sd0, lo=lo, hi=hi)
    else:
        preds["B0"] = dict(lp=elp)
    preds["_M0parts"] = dict(mC=emC, s=es)
    # ---------- 3. 情境向量
    spec = ContextSpec(df, tr)
    Xtr, _ = spec.apply(df, tr)
    Xev, nimp_ev = spec.apply(df, ev)
    params["context"] = dict(center=spec.center, scale=spec.scale, edu_mode=spec.edu_mode, edu_ref=spec.edu_ref,
                             names=spec.names, dropped=spec.dropped)
    notes.append(("情境向量", "", f"教育缺失者歸訓練部分的眾數組({spec.edu_mode});參考組 {spec.edu_ref}"
                                   "(各折/切分的人數不列,以免與全體人數相減得出 <10 的格)"))
    if spec.dropped:
        notes.append(("情境向量", "", f"訓練部分為常數而移除:{','.join(spec.dropped)}"))
    # ---------- 4. B1、B2、R1
    b1 = B1(kind).fit(y_tr, ilp, st[tr])
    for s_, why in b1.notes:
        notes.append(("B1", s_, why))
    params["B1"] = b1.par
    if kind == "quant":
        mu, sd = b1.predict(elp, st[ev], m0.sigma)
        lo, hi = quant_interval(mu, sd)
        preds["B1"] = dict(mu=mu, sd=sd, lo=lo, hi=hi)
    else:
        preds["B1"] = dict(lp=b1.predict(elp, st[ev], None))
    if b1.n_fallback_eval:
        notes.append(("B1", "", "評估個案中有層別沿用 B0(層別見上列)"))
    for name, mdl, fitargs, predargs in (
            ("B2", B2(kind), (y_tr, ilp, d[tr]), (elp, d[ev])),
            ("R1", R1(kind, spec.names), (y_tr, imC, is_, Xtr), (emC, es, Xev))):
        mdl.fit(*fitargs)
        nm, est, se = mdl.params()
        params[name] = dict(names=nm, est=est, se=se, converged=mdl.converged, reason=mdl.reason,
                            n_iter=mdl.f["n_iter"])
        if not mdl.converged:
            notes.append((name, "", f"未收斂({mdl.reason});本折此方法的預測設為缺失,不以其他方法代替"))
        out = mdl.predict(*predargs)
        if kind == "quant":
            mu, sd = out
            lo, hi = quant_interval(mu, sd)
            if not mdl.converged:
                mu, sd, lo, hi = (np.full(len(ev), np.nan) for _ in range(4))
            preds[name] = dict(mu=mu, sd=sd, lo=lo, hi=hi)
        else:
            preds[name] = dict(lp=out if mdl.converged else np.full(len(ev), np.nan))
    t1 = time.perf_counter()
    # ---------- 5. R2
    if kind == "quant" and run_r2:
        cal = df.conf_cal.values[tr]
        Ftr = r2_features(df, tr, spec)
        r2 = R2(r2_engine).fit(Ftr[~cal], y_tr[~cal], Ftr[cal], y_tr[cal])
        lo, hi = r2.predict(r2_features(df, ev, spec))
        preds["R2"] = dict(mu=None, lo=lo, hi=hi)
        params["R2"] = dict(q=r2.q, **r2.info)
        if r2.info["k_gt_n"]:
            notes.append(("R2", "", f"k = {r2.info['k']} > n = {r2.info['n_cal']},q 取最大值"))
        notes.append(("R2", "", f"校正集 L>U 交換 {mask_n(r2.info['n_swap_cal'])} 人;評估 L>U 交換 {mask_n(r2.info['n_swap_eval'])} 人;"
                                f"校正後下界>上界(取中點、寬度 0){mask_n(r2.info['n_cross_eval'])} 人;q = {r2.q:.6g}"))
    t2 = time.perf_counter()
    if timer is not None:
        timer["M0+B1+B2+R1"] = timer.get("M0+B1+B2+R1", 0) + (t1 - t0)
        timer["R2"] = timer.get("R2", 0) + (t2 - t1)
    return preds, params, notes


def run_84(df, Xc, kind, run_r2=True, r2_engine="hgb", timer=None, folds=(1, 2, 3, 4, 5)):
    """外層 5 折;內層 = 其餘 4 個外層折(更改紀錄 2026-12-08 的實作約定)。回傳全體個案的折外預測。"""
    n = len(df)
    fold = df.fold5.values
    out, allp, alln = {}, {}, []
    for k in folds:
        ev = np.flatnonzero(fold == k)
        tr = np.flatnonzero(fold != k)
        preds, params, notes = fit_apply(df, Xc, tr, ev, fold[tr], kind, run_r2, r2_engine, timer)
        allp[k] = params
        alln += [(f"外層折 {k}",) + t for t in notes]
        for m, dct in preds.items():
            for key, v in dct.items():
                if v is None:
                    out.setdefault(m, {})[key] = None
                    continue
                arr = out.setdefault(m, {}).setdefault(key, np.full(n, np.nan))
                arr[ev] = v
    return out, allp, alln


def report_fits(df, kind, b0):
    """報告用的擬合(非評估用):以 8.1 的 M0 折外預測(全體)擬合 B2、R1,情境中心取全體。
    提供 R1 的 b(PRS × 情境)與 g(變異數)參數及標準誤(9.4 引用)。"""
    allrows = np.arange(len(df))
    spec = ContextSpec(df, allrows)
    X, _ = spec.apply(df, allrows)
    y = df.y.values
    res = {}
    r1 = R1(kind, spec.names).fit(y, b0["mC"], b0["s"], X)
    res["R1"] = r1
    res["B2"] = B2(kind).fit(y, b0["lp"], df.d.values)
    # 中心化版本(lead 補充 3b):預測值與 d 減去擬合樣本的平均,只供解讀,不用於預測
    lp_c, d_c = float(np.mean(b0["lp"])), float(np.mean(df.d.values))
    res["B2_centered"] = B2(kind).fit(y, b0["lp"] - lp_c, df.d.values - d_c)
    res["B2_centered"].centers = (lp_c, d_c)
    res["B1"] = B1(kind).fit(y, b0["lp"], df.sex_age.values)
    return res, spec
