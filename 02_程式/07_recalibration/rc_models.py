#!/usr/bin/env python3
"""模型層:M0、B1、B2、R1(自行實作的最大概似)、R2(梯度提升分位數 + CQR)。分析計畫 8.1、8.3。

記號(計畫 8.3):m_C = M0 預測中共變項的部分(含截距),s = M0 的 PRS 係數 × PRS_z,預測值 lp = m_C + s;
x = 情境向量;d = 遺傳距離。二元性狀的 m_C、s、lp 都在 logit 尺度。
"""
import numpy as np
from scipy.special import expit
from rc_common import Z90, SEED, mask_n

MAX_ITER = 100


# ================================================================== 基本估計器
def ols(X, y):
    """最小平方。回傳 (beta, rss, df_resid)。"""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return beta, float(r @ r), len(y) - np.linalg.matrix_rank(X)


def _colscale(X):
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return sd


def logistic(X, y, offset=None, max_iter=MAX_ITER, tol=1e-9):
    """邏輯斯迴歸(Newton–Raphson,步長減半;欄位先依輸入資料的標準差縮放以改善數值,結果換回原尺度)。
    回傳 dict(beta, cov, se, converged, n_iter, loglik, reason)。完全分離或不收斂時 converged=False。"""
    n, p = X.shape
    off = np.zeros(n) if offset is None else offset
    sd = _colscale(X)
    Xs = X / sd
    b = np.zeros(p)

    def ll(b):
        eta = off + Xs @ b
        return float(np.sum(y * eta - np.logaddexp(0, eta)))

    cur = ll(b)
    conv, reason, it = False, "", 0
    for it in range(1, max_iter + 1):
        eta = off + Xs @ b
        pr = expit(eta)
        W = pr * (1 - pr)
        g = Xs.T @ (y - pr)
        H = Xs.T @ (Xs * W[:, None])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            reason = "資訊矩陣奇異"
            break
        t = 1.0
        while True:
            nb = b + t * step
            new = ll(nb)
            if np.isfinite(new) and new >= cur - 1e-12:
                break
            t /= 2
            if t < 1e-10:
                break
        if t < 1e-10:
            reason = "線搜尋失敗"
            break
        b, old, cur = nb, cur, new
        if np.max(np.abs(t * step)) < tol or abs(cur - old) < tol * max(1.0, abs(cur)) * 1e-3:
            conv = True
            break
    else:
        reason = f"超過 {max_iter} 次迭代未收斂"
    eta = off + Xs @ b
    pr = expit(eta)
    W = pr * (1 - pr)
    H = Xs.T @ (Xs * W[:, None])
    try:
        cov_s = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov_s = np.full((p, p), np.nan)
        conv, reason = False, reason or "資訊矩陣奇異"
    beta = b / sd
    cov = cov_s / np.outer(sd, sd)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    if conv and (np.max(np.abs(b)) > 50 or np.min(W) < 1e-12 and np.any(np.abs(eta) > 30)):
        conv, reason = False, "疑似完全分離(係數或線性預測值過大)"
    if not np.all(np.isfinite(beta)):
        conv, reason = False, reason or "係數非有限值"
    return dict(beta=beta, cov=cov, se=se, converged=conv, n_iter=it, loglik=ll(b), reason=reason)


def hetnorm(Z, Wv, y, offset=None, max_iter=MAX_ITER, tol=1e-9):
    """異質變異常態模型的最大概似:y = offset + Zθ + ε,ε ~ N(0, exp(Wv γ))。
    以 Fisher scoring(期望資訊;θ、γ 區塊對角)迭代,步長減半保證對數概似不降;
    標準誤取觀察資訊矩陣(負 Hessian)的反矩陣。回傳 dict(theta, gamma, cov, se, converged, n_iter, loglik, reason)。"""
    n, p = Z.shape
    q = Wv.shape[1]
    off = np.zeros(n) if offset is None else offset
    sz, sw = _colscale(Z), _colscale(Wv)
    Zs, Ws = Z / sz, Wv / sw
    yy = y - off
    th, *_ = np.linalg.lstsq(Zs, yy, rcond=None)
    r = yy - Zs @ th
    ga, *_ = np.linalg.lstsq(Ws, np.log(r * r + 1e-12 * np.var(yy) + 1e-300) + 1.2704, rcond=None)

    def ll(th, ga):
        r = yy - Zs @ th
        lv = Ws @ ga
        return float(-0.5 * np.sum(lv + r * r * np.exp(-lv)))

    cur = ll(th, ga)
    if not np.isfinite(cur):          # 初值不佳時改用常數變異數起點
        ga = np.zeros(q)
        ga[np.argmax(np.all(Ws == Ws[0], axis=0))] = 0.0
        ga, *_ = np.linalg.lstsq(Ws, np.full(n, np.log(np.var(r))), rcond=None)
        cur = ll(th, ga)
    conv, reason, it = False, "", 0
    for it in range(1, max_iter + 1):
        r = yy - Zs @ th
        iv = np.exp(-(Ws @ ga))
        g_t = Zs.T @ (r * iv)
        g_g = 0.5 * Ws.T @ (r * r * iv - 1)
        try:
            d_t = np.linalg.solve(Zs.T @ (Zs * iv[:, None]), g_t)
            d_g = np.linalg.solve(0.5 * Ws.T @ Ws, g_g)
        except np.linalg.LinAlgError:
            reason = "資訊矩陣奇異"
            break
        t = 1.0
        while True:
            nt, ng = th + t * d_t, ga + t * d_g
            new = ll(nt, ng)
            if np.isfinite(new) and new >= cur - 1e-12:
                break
            t /= 2
            if t < 1e-10:
                break
        if t < 1e-10:
            reason = "線搜尋失敗"
            break
        th, ga, old, cur = nt, ng, cur, new
        if max(np.max(np.abs(t * d_t)), np.max(np.abs(t * d_g))) < tol:
            conv = True
            break
    else:
        reason = f"超過 {max_iter} 次迭代未收斂"
    # 觀察資訊(縮放尺度)
    r = yy - Zs @ th
    iv = np.exp(-(Ws @ ga))
    Htt = Zs.T @ (Zs * iv[:, None])
    Htg = Zs.T @ (Ws * (r * iv)[:, None])
    Hgg = 0.5 * Ws.T @ (Ws * (r * r * iv)[:, None])
    H = np.block([[Htt, Htg], [Htg.T, Hgg]])
    try:
        cov_s = np.linalg.inv(H)
        if np.any(np.diag(cov_s) < 0):
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        cov_s = np.full((p + q, p + q), np.nan)
        conv, reason = False, reason or "觀察資訊矩陣非正定"
    sc = np.r_[sz, sw]
    cov = cov_s / np.outer(sc, sc)
    theta, gamma = th / sz, ga / sw
    if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(gamma))):
        conv, reason = False, reason or "參數非有限值"
    return dict(theta=theta, gamma=gamma, cov=cov, se=np.sqrt(np.clip(np.diag(cov), 0, None)),
                converged=conv, n_iter=it, loglik=cur, reason=reason)


# ================================================================== M0(計畫 8.1)
class M0:
    """二元:logit ~ C + PRS_z;數量:OLS,殘差標準差 = sqrt(RSS/(n − p))(單一常數)。
    Xc 含截距欄;在訓練列為常數的欄(截距除外)先移除(由呼叫端給 keep)。"""

    def __init__(self, kind, use_prs=True):
        self.kind, self.use_prs = kind, use_prs

    def fit(self, Xc, z, y, keep):
        self.keep = keep
        X = np.column_stack([Xc[:, keep], z]) if self.use_prs else Xc[:, keep]
        if self.kind == "quant":
            b, rss, dfr = ols(X, y)
            self.beta, self.sigma, self.converged, self.reason = b, np.sqrt(rss / dfr), True, ""
        else:
            f = logistic(X, y)
            self.beta, self.sigma, self.converged, self.reason = f["beta"], np.nan, f["converged"], f["reason"]
        self.n = len(y)
        return self

    def predict(self, Xc, z):
        """回傳 (m_C, s, lp)。"""
        if self.use_prs:
            mC = Xc[:, self.keep] @ self.beta[:-1]
            s = self.beta[-1] * z
        else:
            mC = Xc[:, self.keep] @ self.beta
            s = np.zeros(len(z))
        return mC, s, mC + s

    @property
    def prs_coef(self):
        return self.beta[-1] if self.use_prs else 0.0


# ================================================================== 重新校準層
def quant_interval(mu, sd):
    return mu - Z90 * sd, mu + Z90 * sd


class B1:
    """性別 × 年齡層分層。數量:每層 OLS 性狀 ~ a_s + b_s·預測值,σ_s² = RSS/(n_s − 2);
    二元:每層 logit ~ a_s + b_s·logit(預期風險)。某層病例或對照 < 100(或不收斂)時沿用 B0 並註記。"""

    def __init__(self, kind):
        self.kind = kind

    def fit(self, y, lp, strata):
        self.par, self.notes = {}, []
        for s in sorted(set(strata)):
            m = strata == s
            X = np.column_stack([np.ones(m.sum()), lp[m]])
            if self.kind == "quant":
                if m.sum() < 3:
                    self.par[s] = None
                    self.notes.append((s, "訓練列 <3,沿用 B0"))
                    continue
                b, rss, dfr = ols(X, y[m])
                self.par[s] = dict(a=b[0], b=b[1], sigma=np.sqrt(rss / dfr), n=int(m.sum()))
            else:
                nc, nk = int(y[m].sum()), int(m.sum() - y[m].sum())
                if nc < 100 or nk < 100:
                    self.par[s] = None
                    self.notes.append((s, "訓練部分此層病例或對照 <100,沿用 B0"))
                    continue
                f = logistic(X, y[m])
                if not f["converged"]:
                    self.par[s] = None
                    self.notes.append((s, f"不收斂({f['reason']}),沿用 B0"))
                    continue
                self.par[s] = dict(a=f["beta"][0], b=f["beta"][1], se_a=f["se"][0], se_b=f["se"][1],
                                   n=int(m.sum()), cases=nc)
        return self

    def predict(self, lp, strata, b0_sigma):
        """數量:回傳 (mu, sd);二元:回傳 lp。層別沒有參數者沿用 B0。"""
        mu = lp.copy()
        sd = np.full(len(lp), b0_sigma) if self.kind == "quant" else None
        fb = np.zeros(len(lp), bool)
        for s in set(strata):
            m = strata == s
            p = self.par.get(s)
            if p is None:
                fb[m] = True
                continue
            mu[m] = p["a"] + p["b"] * lp[m]
            if self.kind == "quant":
                sd[m] = p["sigma"]
        self.n_fallback_eval = int(fb.sum())
        return (mu, sd) if self.kind == "quant" else mu


def _b2_design(lp, d):
    return np.column_stack([np.ones(len(lp)), d, lp, d * lp])


class B2:
    """只用遺傳距離 d。數量:性狀 ~ (a0 + a1 d) + (b0 + b1 d)·預測值,log σ² = g0 + g1 d(最大概似);
    二元:logit ~ (a0 + a1 d) + (b0 + b1 d)·logit(預期風險)。"""
    NAMES = ["a0", "a1_d", "b0", "b1_d"]

    def __init__(self, kind):
        self.kind = kind

    def fit(self, y, lp, d):
        Z = _b2_design(lp, d)
        if self.kind == "quant":
            self.f = hetnorm(Z, np.column_stack([np.ones(len(d)), d]), y)
        else:
            self.f = logistic(Z, y)
        self.converged, self.reason = self.f["converged"], self.f["reason"]
        return self

    def predict(self, lp, d):
        Z = _b2_design(lp, d)
        if self.kind == "quant":
            mu = Z @ self.f["theta"]
            sd = np.exp(0.5 * (self.f["gamma"][0] + self.f["gamma"][1] * d))
            return mu, sd
        return Z @ self.f["beta"]

    def params(self):
        if self.kind == "quant":
            names = self.NAMES + ["g0", "g1_d"]
            est = np.r_[self.f["theta"], self.f["gamma"]]
        else:
            names, est = self.NAMES, self.f["beta"]
        return names, est, self.f["se"]


def _r1_design(s, X):
    n = len(s)
    return np.column_stack([np.ones(n), X, s, X * s[:, None]])


class R1:
    """CalPred 式情境相依模型(Hou 2024 的式子,自行以最大概似實作)。
    數量:性狀 ~ (a0 + aᵀx) + m_C + (b0 + bᵀx)·s,log σ² = g0 + gᵀx;
    二元:logit ~ (a0 + aᵀx) + m_C + (b0 + bᵀx)·s(m_C 為 offset,係數固定 1)。"""

    def __init__(self, kind, xnames):
        self.kind, self.xnames = kind, list(xnames)

    def fit(self, y, mC, s, X):
        Z = _r1_design(s, X)
        if self.kind == "quant":
            self.f = hetnorm(Z, np.column_stack([np.ones(len(s)), X]), y, offset=mC)
        else:
            self.f = logistic(Z, y, offset=mC)
        self.converged, self.reason = self.f["converged"], self.f["reason"]
        return self

    def predict(self, mC, s, X):
        Z = _r1_design(s, X)
        if self.kind == "quant":
            mu = mC + Z @ self.f["theta"]
            sd = np.exp(0.5 * (np.column_stack([np.ones(len(s)), X]) @ self.f["gamma"]))
            return mu, sd
        return mC + Z @ self.f["beta"]

    def params(self):
        names = (["a0"] + [f"a_{n}" for n in self.xnames] + ["b0"] + [f"b_{n}" for n in self.xnames])
        if self.kind == "quant":
            names += ["g0"] + [f"g_{n}" for n in self.xnames]
            est = np.r_[self.f["theta"], self.f["gamma"]]
        else:
            est = self.f["beta"]
        return names, est, self.f["se"]


# ------------------------------------------------------------------ R2
GBM_PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.05, min_samples_leaf=200)   # 計畫 8.3,不調參


def make_gbm(alpha, engine="hgb"):
    """engine='hgb'(預設;lead 2026-12-08 決定,已記入計畫第 12 節):HistGradientBoostingRegressor,
      max_iter=300、max_depth=3、learning_rate=0.05、min_samples_leaf=200、max_leaf_nodes=None、early_stopping=False、
      random_state=SEED;特徵分箱(≤255 箱)。
    engine='gbr':GradientBoostingRegressor(四個超參數一一對應、精確分裂;約慢 30–50 倍,保留作對照)。"""
    if engine == "gbr":
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(loss="quantile", alpha=alpha, subsample=1.0, max_features=None,
                                         random_state=SEED, **GBM_PARAMS)
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(loss="quantile", quantile=alpha, max_iter=GBM_PARAMS["n_estimators"],
                                         max_depth=GBM_PARAMS["max_depth"], max_leaf_nodes=None,
                                         learning_rate=GBM_PARAMS["learning_rate"],
                                         min_samples_leaf=GBM_PARAMS["min_samples_leaf"], l2_regularization=0.0,
                                         early_stopping=False, random_state=SEED)


def cqr_q(L, U, y):
    """CQR 的 q:E = max(L − y, y − U);k = ⌈0.9(n+1)⌉(整數運算),k > n 取最大值並註記。L > U 先交換。"""
    sw = L > U
    L, U = np.where(sw, U, L), np.where(sw, L, U)
    E = np.maximum(L - y, y - U)
    n = len(E)
    k = (9 * (n + 1) + 9) // 10
    Es = np.sort(E)
    if k > n:
        return float(Es[-1]), dict(n_cal=n, k=k, k_gt_n=True, n_swap_cal=int(sw.sum()))
    return float(Es[k - 1]), dict(n_cal=n, k=k, k_gt_n=False, n_swap_cal=int(sw.sum()))


def cqr_apply(L, U, q):
    sw = L > U
    L, U = np.where(sw, U, L), np.where(sw, L, U)
    lo, hi = L - q, U + q
    cross = lo > hi
    mid = 0.5 * (lo + hi)
    lo = np.where(cross, mid, lo)
    hi = np.where(cross, mid, hi)
    return lo, hi, dict(n_swap_eval=int(sw.sum()), n_cross_eval=int(cross.sum()))


class R2:
    """分位數梯度提升(5%、95%)+ conformalized quantile regression。"""

    def __init__(self, engine="hgb"):
        self.engine = engine

    def fit(self, Xtr, ytr, Xcal, ycal):
        self.lo = make_gbm(0.05, self.engine).fit(Xtr, ytr)
        self.hi = make_gbm(0.95, self.engine).fit(Xtr, ytr)
        self.q, self.info = cqr_q(self.lo.predict(Xcal), self.hi.predict(Xcal), ycal)
        self.info["n_train"] = len(ytr)
        return self

    def predict(self, X):
        lo, hi, inf = cqr_apply(self.lo.predict(X), self.hi.predict(X), self.q)
        self.info.update(inf)
        return lo, hi
