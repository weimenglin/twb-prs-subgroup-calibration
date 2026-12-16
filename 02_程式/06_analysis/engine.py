#!/usr/bin/env python3
"""主分析引擎:對一個「性狀 × PRS」計算第 7、8.1–8.2 節的全部指標(全體與每個子群)。

設計:
  - Engine(d) 由點估計樣本建立「計畫物件」plan(子群可分析與否、各子群的共變項欄、溫啟動係數、
    十分位合併表、弱效應旗標、共變項中心化常數)。plan 只含子群層級資訊,不含個人資料。
  - Engine.compute(w) 以次數權重 w 計算所有指標;點估計 = compute(全為 1)。
    bootstrap 第 b 次 = compute(w_b),w_b 為以個人為單位重抽的次數(an_lib.boot_weights)。
    折別固定:重抽出的重複個案以權重留在原折(9.2),每次都重擬 M0(5 折)與全部子群指標。
  - 以權重實作與「實際把重抽資料展開後不加權計算」數學上等價;tests/test_units.py 驗證。
"""
import numpy as np
from scipy import sparse
from scipy.special import expit

import an_lib as L

MQ = list(L.METRICS_Q)
MB = list(L.METRICS_B)


def ols_from_gram(Gs, cols, yi):
    A = Gs[np.ix_(cols, cols)]
    b = Gs[cols, yi]
    beta = np.linalg.lstsq(A, b, rcond=None)[0]
    return beta, Gs[yi, yi] - beta @ b


def select_cols(X, base_cols, tol=1e-9):
    """5.3:去掉在子群內為常數的共變項;另依序去掉與已選欄線性相依者(例如女性子群內的 年齡×女性 = 年齡)。
    以中心化後的欄做秩檢查;截距一律保留。"""
    keep = [0]
    Xc = X - X.mean(0)
    cur = np.zeros((X.shape[0], 0))
    for j in base_cols:
        if j == 0:
            continue
        col = Xc[:, j]
        if np.std(X[:, j]) < 1e-12:
            continue
        cand = np.column_stack([cur, col])
        s = np.linalg.svd(cand / np.maximum(np.linalg.norm(cand, axis=0), 1e-300), compute_uv=False)
        if s[-1] > tol * s[0] and s[-1] > 1e-7:
            keep.append(j)
            cur = cand
    return keep


class Engine:
    def __init__(self, d, plan=None):
        self.d = d
        self.tt = d["ttype"]
        self.n = d["n"]
        if plan is None:
            plan = self._base_plan()
            self.plan = plan
            self._setup()
            self._finish_plan()
        else:
            self.plan = plan
            self._setup()

    # ------------------------------------------------------------ plan(點估計樣本)
    def _base_plan(self):
        d = self.d
        consts = dict(age_mu=float(d["age"].mean()), age_sd=float(d["age"].std()),
                      pc_mu=d["pcs"].mean(0), pc_sd=d["pcs"].std(0))
        groups = []
        for name, col, levels, cls in L.FACETS:
            code = d["facets"][name]
            for j, lv in enumerate(levels):
                m = code == j
                n = int(m.sum())
                g = dict(facet=name, fclass=cls, level=lv, n=n)
                if self.tt == "binary":
                    g["cases"] = int(d["y"][m].sum())
                    g["controls"] = n - g["cases"]
                    if g["cases"] < L.MIN_CASE or g["controls"] < L.MIN_CTRL:
                        why = []
                        if g["cases"] < L.MIN_CASE:
                            why.append("病例 <100")
                        if g["controls"] < L.MIN_CTRL:
                            why.append("對照 <100")
                        g["analyzable"], g["reason"] = False, "、".join(why)
                    else:
                        g["analyzable"], g["reason"] = True, ""
                else:
                    g["analyzable"] = n >= L.MIN_N_QUANT
                    g["reason"] = "" if g["analyzable"] else "n <1000"
                groups.append(g)
            if col is not None:
                groups_aux = int((code < 0).sum())
                for g in groups:
                    if g["facet"] == name:
                        g["facet_missing_n"] = groups_aux
        y_shift = float(d["y"].mean()) if self.tt == "quant" else 0.0
        # 全樣本內為常數或線性相依的共變項(例如只含 TWB1 時的晶片)從整個分析(含 M0)移除
        Xall = L.cov_matrix(d, consts)
        names = L.cov_names(d["pcs"].shape[1])
        keep = select_cols(Xall, list(range(Xall.shape[1])))
        return dict(ttype=self.tt, consts=consts, groups=groups, y_shift=y_shift, keep_cov=keep,
                    cov_names=[names[j] for j in keep], cov_dropped_global=[names[j] for j in range(len(names)) if j not in keep])

    def _setup(self):
        d, plan = self.d, self.plan
        n = self.n
        self.XC = L.cov_matrix(d, plan["consts"])[:, plan["keep_cov"]]
        self.P = P = self.XC.shape[1]          # 共變項欄數(含截距);PRS 在第 P 欄,性狀在第 P+1 欄
        self.IP, self.IY = P, P + 1
        self.XF = np.column_stack([self.XC, d["prs"]])
        self.y = d["y"].astype(float)
        self.yc = self.y - plan["y_shift"]
        self.Z = np.column_stack([self.XF, self.yc])          # C(P 欄)、PRS_z、性狀
        self.groups = plan["groups"]
        self.G = len(self.groups)
        F = len(L.FACETS)
        gid = np.full((n, F), self.G, dtype=np.int32)
        gi = 0
        self.facet_slices = []
        for fi, (name, col, levels, cls) in enumerate(L.FACETS):
            code = d["facets"][name]
            m = code >= 0
            gid[m, fi] = gi + code[m]
            self.facet_slices.append((name, gi, gi + len(levels)))
            gi += len(levels)
        assert gi == self.G
        self.gid = gid
        self.gid_flat = gid.ravel()
        rows = np.repeat(np.arange(n), F)
        mm = self.gid_flat < self.G
        self.MT = sparse.csr_matrix((np.ones(mm.sum()), (self.gid_flat[mm], rows[mm])), shape=(self.G, n))
        self.sub_idx = [np.flatnonzero(gid[:, self._facet_of(g)] == g) for g in range(self.G)]
        self.analyzable = np.array([g["analyzable"] for g in self.groups])
        fold = d["fold"]
        self.fold_idx = [np.flatnonzero(fold == k) for k in range(5)]
        self.train_idx = [np.flatnonzero(fold != k) for k in range(5)]
        if self.tt == "binary":
            # PRS 單獨的 AUC:分數固定,排序可預先算(所有面向一起,以全域子群代碼)
            self.prs_sort = [L.sorted_groups(gid[:, fi], d["prs"]) for fi in range(F)]

    def _facet_of(self, g):
        for fi, (_, a, b) in enumerate(self.facet_slices):
            if a <= g < b:
                return fi
        raise IndexError(g)

    def _finish_plan(self):
        """點估計前的子群層級設定 + 一次點估計(取得溫啟動值、弱效應旗標、十分位合併表)。"""
        plan = self.plan
        cols = []
        for g in range(self.G):
            if not self.analyzable[g]:
                cols.append(None)
                continue
            idx = self.sub_idx[g]
            cols.append(select_cols(self.XC[idx], list(range(self.P))))
        plan["cols"] = cols
        nm = plan["cov_names"]
        plan["dropped_cols"] = [None if c is None else [nm[j] for j in range(self.P) if j not in c] for c in cols]
        # 全體 M0(不交叉擬合)的 PRS 係數 |z|:8.2 弱效應規則
        if self.tt == "quant":
            Gt = self.Z.T @ self.Z
            P = self.P
            A = Gt[:P + 1, :P + 1]
            beta = np.linalg.solve(A, Gt[:P + 1, P + 1])
            rss = Gt[P + 1, P + 1] - beta @ Gt[:P + 1, P + 1]
            s2 = rss / (self.n - (P + 1))
            se = np.sqrt(s2 * np.linalg.inv(A)[P, P])
            plan["m0_full"] = dict(beta=beta, z_prs=float(beta[P] / se))
        else:
            f = L.logit_fit(self.XF, self.y, np.ones(self.n), want_se=True)
            z = float(f["beta"][self.P] / f["se"][self.P]) if f["status"] == "ok" else np.nan
            plan["m0_full"] = dict(beta=f["beta"], z_prs=z, status=f["status"])
            plan["warm_m0"] = [f["beta"].copy() for _ in range(5)]
            plan["warm_m0c"] = [f["beta"][:self.P].copy() for _ in range(5)]
            plan["warm_or"] = [None] * self.G
        plan["weak_prs"] = bool(not np.isfinite(plan["m0_full"]["z_prs"]) or abs(plan["m0_full"]["z_prs"]) < L.WEAK_Z)
        plan["dec_map"] = None
        res = self.compute(np.ones(self.n), point=True)
        if self.tt == "binary":
            plan["warm_m0"] = res["fits"]["m0"]
            plan["warm_m0c"] = res["fits"]["m0c"]
            plan["warm_or"] = res["fits"]["or_beta"]
            plan["dec_map"] = self._merge_deciles(res)
            plan["warm_cal"] = res["fits"]["cal_beta"]
        plan["point_status"] = res["fits"]

    def _merge_deciles(self, res):
        """8.2:風險十分位(依全體預期風險切);某十分位在子群內病例或非病例 < 10 時與相鄰十分位合併。
        實作:由低到高累加,累加到病例與非病例皆 ≥ 10 才結束一組;最後不足的一組併入前一組。"""
        bins = res["dec_bin"]
        y = self.y
        maps = []
        for g in range(self.G):
            if not self.analyzable[g]:
                maps.append(None)
                continue
            idx = self.sub_idx[g]
            cases = np.bincount(bins[idx], weights=y[idx], minlength=10)
            tot = np.bincount(bins[idx], minlength=10).astype(float)
            ctrl = tot - cases
            slot = np.zeros(10, dtype=np.int64)
            s, ca, co = 0, 0.0, 0.0
            for k in range(10):
                slot[k] = s
                ca += cases[k]
                co += ctrl[k]
                if ca >= 10 and co >= 10 and k < 9:
                    s += 1
                    ca = co = 0.0
            if (ca < 10 or co < 10) and s > 0:      # 最後一組不足 → 併入前一組
                slot[slot == s] = s - 1
            maps.append(slot)
        return maps

    # ------------------------------------------------------------ 共用:Gram 型子群線性迴歸(E1 / R²_o)
    def _linear_subgroups(self, Zw, Gt, out_inc, out_beta=None, out_pr=None, which=None):
        plan = self.plan
        for g in range(self.G):
            if not self.analyzable[g] or (which is not None and not which[g]):
                continue
            cols = plan["cols"][g]
            if self.groups[g]["facet"] == "全體":
                Gs = Gt
            else:
                idx = self.sub_idx[g]
                Gs = Zw[idx].T @ self.Z[idx]
            W = Gs[0, 0]
            IY, IP = self.IY, self.IP
            tss = Gs[IY, IY] - Gs[0, IY] ** 2 / W
            _, rssC = ols_from_gram(Gs, cols, IY)
            bF, rssF = ols_from_gram(Gs, cols + [IP], IY)
            out_inc[g] = (rssC - rssF) / tss
            if out_beta is not None:
                out_beta[g] = bF[-1]
            if out_pr is not None:
                pr2 = max(rssC - rssF, 0.0) / rssC
                out_pr[g] = np.sign(bF[-1]) * np.sqrt(pr2)

    # ------------------------------------------------------------ 計算
    def compute(self, w, point=False):
        if self.tt == "quant":
            return self._compute_quant(w, point)
        return self._compute_binary(w, point)

    def _dec_bins(self, pred, w):
        cuts = L.wquantile_cuts(pred, w, [k / 10 for k in range(1, 10)])
        return np.searchsorted(cuts, pred, side="left").astype(np.int64)

    def _compute_quant(self, w, point):
        G, Z, XF, XC = self.G, self.Z, self.XF, self.XC
        th = np.full((G, len(MQ)), np.nan)
        Zw = Z * w[:, None]
        Gf = [Zw[fi].T @ Z[fi] for fi in self.fold_idx]
        Gt = sum(Gf)
        n = self.n
        yhat = np.empty(n); yhatC = np.empty(n); mC = np.empty(n); s = np.empty(n); sig = np.empty(n)
        betas = []
        for k, fi in enumerate(self.fold_idx):
            Gk = Gt - Gf[k]
            P = self.P
            bF, rssF = ols_from_gram(Gk, list(range(P + 1)), P + 1)
            bC, _ = ols_from_gram(Gk, list(range(P)), P + 1)
            Ntr = Gk[0, 0]
            sg = np.sqrt(rssF / (Ntr - (P + 1)))
            yhat[fi] = XF[fi] @ bF
            yhatC[fi] = XC[fi] @ bC
            mC[fi] = XC[fi] @ bF[:P]
            s[fi] = bF[P] * self.d["prs"][fi]
            sig[fi] = sg
            betas.append(dict(bF=bF, bC=bC, sigma=sg))
        yc = self.yc
        e = yc - yhat
        eC = yc - yhatC
        rc = yc - mC
        a = np.abs(e)
        L90, U90 = yhat - L.Z90 * sig, yhat + L.Z90 * sig
        al = L.WINKLER_ALPHA
        wink = (U90 - L90) + (2 / al) * np.maximum(L90 - yc, 0) + (2 / al) * np.maximum(yc - U90, 0)
        Q = np.column_stack([np.ones(n), a <= L.Z50 * sig, a <= L.Z90 * sig, a <= L.Z95 * sig, sig, wink,
                             e, e * e, eC * eC, s, s * s, rc, rc * s]) * w[:, None]
        S = self.MT @ Q
        W = S[:, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            col = {m: i for i, m in enumerate(MQ)}
            th[:, col["cov50"]] = S[:, 1] / W
            th[:, col["cov90"]] = S[:, 2] / W
            th[:, col["cov95"]] = S[:, 3] / W
            th[:, col["width50"]] = 2 * L.Z50 * S[:, 4] / W
            th[:, col["width90"]] = 2 * L.Z90 * S[:, 4] / W
            th[:, col["width95"]] = 2 * L.Z95 * S[:, 4] / W
            th[:, col["winkler90"]] = S[:, 5] / W
            th[:, col["mean_bias"]] = S[:, 6] / W
            th[:, col["m0_oof_inc_r2"]] = 1 - S[:, 7] / S[:, 8]
            if not self.plan["weak_prs"]:
                num = S[:, 12] - S[:, 11] * S[:, 9] / W
                den = S[:, 10] - S[:, 9] ** 2 / W
                th[:, col["prs_cal_slope"]] = num / den
        inc = np.full(G, np.nan); bet = np.full(G, np.nan); pr = np.full(G, np.nan)
        self._linear_subgroups(Zw, Gt, inc, bet, pr)
        th[:, col["inc_r2"]] = inc
        th[:, col["beta_prs"]] = bet
        th[:, col["partial_r"]] = pr
        th[~self.analyzable] = np.nan
        # 預測值十分位(依全體預測值切)
        bins = self._dec_bins(yhat, w)
        dec = self._decile_sums(bins, w, yc, yhat, None)
        dec[:, :, 0] += self.plan["y_shift"]
        dec[:, :, 1] += self.plan["y_shift"]
        out = dict(theta=th, dec=dec)
        if point:
            out.update(dec_bin=bins, oof=dict(yhat=yhat + self.plan["y_shift"], yhat_c=yhatC + self.plan["y_shift"],
                                              m_c=mC + self.plan["y_shift"], s=s, sigma=sig),
                       fits=dict(m0=betas, status="ok"))
        out["inter"] = dict(e=e, sig=sig)
        return out

    def _decile_sums(self, bins, w, yv, pv, dec_map):
        """回傳 (G, 10, 2):每個子群 × 十分位(或合併後的組)的 觀察平均、預測平均。"""
        G, F = self.G, len(L.FACETS)
        if dec_map is None:
            slot = np.repeat(bins[:, None], F, 1)
        else:
            mp = np.stack([m if m is not None else np.zeros(10, np.int64) for m in dec_map] + [np.zeros(10, np.int64)])
            slot = mp[self.gid, bins[:, None]]
        key = (self.gid * 10 + slot).ravel()
        wr = np.repeat(w, F)
        mlen = (G + 1) * 10
        sw = np.bincount(key, weights=wr, minlength=mlen)[:G * 10]
        sy = np.bincount(key, weights=wr * np.repeat(yv, F), minlength=mlen)[:G * 10]
        sp = np.bincount(key, weights=wr * np.repeat(pv, F), minlength=mlen)[:G * 10]
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.stack([sy / sw, sp / sw], 1).reshape(G, 10, 2)
        out[np.repeat((sw == 0).reshape(G, 10)[..., None], 2, 2)] = np.nan
        out[~self.analyzable] = np.nan
        return out

    def _compute_binary(self, w, point):
        G, XF, XC, y = self.G, self.XF, self.XC, self.y
        plan = self.plan
        col = {m: i for i, m in enumerate(MB)}
        th = np.full((G, len(MB)), np.nan)
        n = self.n
        F = len(L.FACETS)
        # ---- M0 與不含 PRS 的共同模型,5 折交叉擬合
        lp = np.empty(n); lpC = np.empty(n); mC = np.empty(n); s = np.empty(n)
        m0_ok = True
        fits_m0, fits_m0c, st = [], [], []
        for k, fi in enumerate(self.fold_idx):
            tr = self.train_idx[k]
            fF = L.logit_fit(XF[tr], y[tr], w[tr], beta0=plan["warm_m0"][k])
            fC = L.logit_fit(XC[tr], y[tr], w[tr], beta0=plan["warm_m0c"][k])
            st.append((fF["status"], fC["status"]))
            if fF["status"] not in ("ok",) or fC["status"] not in ("ok",):
                m0_ok = False
            bF, bC = fF["beta"], fC["beta"]
            fits_m0.append(bF); fits_m0c.append(bC)
            lp[fi] = XF[fi] @ bF
            lpC[fi] = XC[fi] @ bC
            mC[fi] = XC[fi] @ bF[:self.P]
            s[fi] = bF[self.P] * self.d["prs"][fi]
        p = expit(lp)
        pC = expit(lpC)
        Q = np.column_stack([np.ones(n), y, p, (y - p) ** 2, (y - pC) ** 2]) * w[:, None]
        S = self.MT @ Q
        W = S[:, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            P = S[:, 1] / W
            if m0_ok:
                th[:, col["oe"]] = S[:, 1] / S[:, 2]
                th[:, col["log_oe"]] = np.log(S[:, 1] / S[:, 2])
                th[:, col["brier"]] = S[:, 3] / W
                th[:, col["brier_c"]] = S[:, 4] / W
                th[:, col["scaled_brier"]] = 1 - S[:, 3] / S[:, 4]
        # ---- PRS_z 單獨的 AUC(E3)
        auc = np.full(G, np.nan)
        for fi in range(F):
            o, starts, gc = self.prs_sort[fi]
            a = L.grouped_auc(o, starts, gc, y, w, G + 1)[:G]
            _, g0, g1 = self.facet_slices[fi]
            auc[g0:g1] = a[g0:g1]
        th[:, col["auc"]] = auc
        # ---- 折外預測的 AUC(ΔAUC)
        if m0_ok:
            for key, sc in (("auc_m0", lp), ("auc_m0c", lpC)):
                ordr = np.argsort(sc, kind="stable")
                vals = np.full(G, np.nan)
                for fi in range(F):
                    code = self.gid[:, fi]
                    oc = ordr[np.argsort(code[ordr], kind="stable")]
                    oc = oc[code[oc] < G]
                    cs, ss = code[oc], sc[oc]
                    newg = np.ones(len(oc), bool)
                    newg[1:] = (cs[1:] != cs[:-1]) | (ss[1:] != ss[:-1])
                    starts = np.flatnonzero(newg)
                    a = L.grouped_auc(oc, starts, cs[starts], y, w, G + 1)[:G]
                    _, g0, g1 = self.facet_slices[fi]
                    vals[g0:g1] = a[g0:g1]
                th[:, col[key]] = vals
            th[:, col["delta_auc"]] = th[:, col["auc_m0"]] - th[:, col["auc_m0c"]]
        # ---- 校準截距、校準斜率、PRS 校準斜率(各子群各自的小型邏輯斯迴歸)
        cal_ok, cal_beta = {}, {}
        if m0_ok:
            gidf = self.gid_flat
            yr = np.repeat(y, F); wr = np.repeat(w, F)
            lpr = np.repeat(lp, F)
            act = self.analyzable.copy()
            wc = plan.get("warm_cal") or {}
            ini = lambda k, d0: np.where(np.isfinite(wc[k]), wc[k], d0) if k in wc else d0  # noqa: E731
            b1, ok1 = L.grouped_logit(gidf, G, np.ones((len(gidf), 1)), yr, wr, lpr, ini("cal_intercept", np.zeros((G, 1))), act)
            th[:, col["cal_intercept"]] = b1[:, 0]
            b2, ok2 = L.grouped_logit(gidf, G, np.column_stack([np.ones(len(gidf)), lpr]), yr, wr, np.zeros(len(gidf)),
                                      ini("cal_slope", np.tile([0.0, 1.0], (G, 1))), act)
            th[:, col["cal_slope"]] = b2[:, 1]
            cal_ok = dict(cal_intercept=ok1, cal_slope=ok2)
            cal_beta = dict(cal_intercept=b1, cal_slope=b2)
            if not plan["weak_prs"]:
                b3, ok3 = L.grouped_logit(gidf, G, np.column_stack([np.ones(len(gidf)), np.repeat(s, F)]), yr, wr,
                                          np.repeat(mC, F), ini("prs_cal_slope", np.tile([0.0, 1.0], (G, 1))), act)
                th[:, col["prs_cal_slope"]] = b3[:, 1]
                cal_ok["prs_cal_slope"] = ok3
                cal_beta["prs_cal_slope"] = b3
        # ---- 每 SD 勝算比(子群內 結局 ~ C + PRS_z)
        or_beta = [None] * G
        or_status = [None] * G
        for g in range(G):
            if not self.analyzable[g]:
                continue
            cols = plan["cols"][g] + [self.IP]
            idx = self.sub_idx[g] if self.groups[g]["facet"] != "全體" else slice(None)
            warm = plan["warm_or"][g]
            f = L.logit_fit(XF[idx][:, cols], y[idx], w[idx], beta0=warm)
            or_status[g] = f["status"]
            or_beta[g] = f["beta"]
            if f["status"] == "ok":
                th[g, col["log_or"]] = f["beta"][-1]
                th[g, col["or_per_sd"]] = np.exp(f["beta"][-1])
        # ---- 觀察尺度增量 R²(線性機率模型)與 liability R²
        Zw = self.Z * w[:, None]
        Gt = Zw.T @ self.Z
        r2o = np.full(G, np.nan)
        self._linear_subgroups(Zw, Gt, r2o)
        th[:, col["r2_o"]] = r2o
        Pall = P[0]
        th[:, col["r2_l_kp"]] = L.liability_r2(r2o, P, P)
        th[:, col["r2_l_kall"]] = L.liability_r2(r2o, np.full(G, Pall), P)
        th[~self.analyzable] = np.nan
        # ---- 風險十分位
        bins = self._dec_bins(p, w)
        if m0_ok:
            dec = self._decile_sums(bins, w, y, p, plan["dec_map"])
        else:
            dec = np.full((G, 10, 2), np.nan)
        out = dict(theta=th, dec=dec, inter=dict(p=p, m0_ok=m0_ok))
        if point:
            out.update(dec_bin=bins, oof=dict(p=p, p_c=pC, lp=lp, m_c=mC, s=s),
                       fits=dict(m0=fits_m0, m0c=fits_m0c, m0_status=st, m0_ok=m0_ok, or_beta=or_beta,
                                 or_status=or_status, cal_ok={k: v.tolist() for k, v in cal_ok.items()},
                                 cal_beta=cal_beta))
        return out

    # ------------------------------------------------------------ 指標狀態(點估計)
    def metric_status(self, theta_point):
        """回傳 (G, M) 的 (status, reason)。"""
        plan = self.plan
        names = MQ if self.tt == "quant" else MB
        stat = np.empty((self.G, len(names)), dtype=object)
        reas = np.empty((self.G, len(names)), dtype=object)
        ps = plan.get("point_status", {})
        for g in range(self.G):
            for j, m in enumerate(names):
                if not self.analyzable[g]:
                    stat[g, j], reas[g, j] = "人數不足,未分析", self.groups[g]["reason"]
                    continue
                if m == "prs_cal_slope" and plan["weak_prs"]:
                    zz = plan['m0_full']['z_prs']
                    stat[g, j] = "PRS 效應過弱,未估計"
                    reas[g, j] = f"全體 M0 的 PRS 係數 |z| = {abs(zz):.2f} < 4" if np.isfinite(zz) else "全體 M0 無法擬合,無法判定 PRS 效應"
                    continue
                if self.tt == "binary":
                    m0based = m in ("delta_auc", "auc_m0", "auc_m0c", "oe", "log_oe", "cal_intercept", "cal_slope",
                                    "prs_cal_slope", "brier", "brier_c", "scaled_brier")
                    if m0based and not ps.get("m0_ok", True):
                        stat[g, j], reas[g, j] = "模型不收斂,未分析", "共同模型 M0 的交叉擬合未收斂或完全分離"
                        continue
                    if m in ("log_or", "or_per_sd") and ps.get("or_status", [None] * self.G)[g] != "ok":
                        s_ = ps["or_status"][g]
                        stat[g, j] = "完全分離,未分析" if s_ == "separation" else "模型不收斂,未分析"
                        reas[g, j] = f"子群內邏輯斯迴歸:{s_}"
                        continue
                    if m in ps.get("cal_ok", {}) and not ps["cal_ok"][m][g]:
                        stat[g, j], reas[g, j] = "模型不收斂,未分析", "校準模型未收斂"
                        continue
                if not np.isfinite(theta_point[g, j]):
                    stat[g, j], reas[g, j] = "無法計算", "點估計無法計算"
                    continue
                stat[g, j], reas[g, j] = "可分析", ""
        return stat, reas

    # ------------------------------------------------------------ 隨機四組診斷(9.1 最後一段)
    def setup_diag(self, n_part, seed):
        """建立 n_part 個與任何變項無關的隨機四組分割;每個分割在點估計樣本上依 4.4 判定可分析。"""
        n = self.n
        rng = np.random.default_rng([seed, 4, n_part])
        self.diag_codes = rng.integers(0, 4, size=(n_part, n)).astype(np.int16)
        y = self.y
        an = np.zeros((n_part, 4), bool)
        for r in range(n_part):
            c = self.diag_codes[r]
            nn = np.bincount(c, minlength=4)
            if self.tt == "quant":
                an[r] = nn >= L.MIN_N_QUANT
            else:
                ca = np.bincount(c, weights=y, minlength=4)
                an[r] = (ca >= L.MIN_CASE) & (nn - ca >= L.MIN_CTRL)
        self.diag_an = an
        self.diag_cols = list(range(self.P))
        if self.tt == "quant":
            # 每人的 Z⊗Z 上三角(171 欄);子群 Gram = Σ w·1{組}·(Z⊗Z),以一次 GEMM 算出所有分割
            iu = np.triu_indices(self.P + 2)
            self._iu = iu
            self._O = self.Z[:, iu[0]] * self.Z[:, iu[1]]
        else:
            self.diag_sort = [L.sorted_groups(self.diag_codes[r], self.d["prs"]) for r in range(n_part)]
            self.diag_warm = None

    def _gram_from_tri(self, v):
        G = np.zeros((self.P + 2, self.P + 2))
        G[self._iu] = v
        return G + np.triu(G, 1).T

    def compute_diag(self, w, inter, chunk=25):
        """回傳 (n_part, 4, m) 只含確認性指標(數量:inc_r2, cov90;二元:auc, log_oe, cal_slope)。
        估計量與主分析相同(子群內巢狀迴歸用全部共變項;隨機分組內沒有常數共變項)。"""
        R = self.diag_codes.shape[0]
        y = self.y
        n = self.n
        if self.tt == "quant":
            out = np.full((R, 4, 2), np.nan)
            cover = (np.abs(inter["e"]) <= L.Z90 * inter["sig"]).astype(float)
            rows = np.arange(n)
            for r0 in range(0, R, chunk):
                rs = range(r0, min(R, r0 + chunk))
                E = np.zeros((n, 4 * len(rs)))
                for k, r in enumerate(rs):
                    E[rows, 4 * k + self.diag_codes[r]] = w
                S = self._O.T @ E                                   # 171 × (4·分割數)
                Wc = (cover[:, None] * E).sum(0)
                Wn = E.sum(0)
                for k, r in enumerate(rs):
                    for j in range(4):
                        c = 4 * k + j
                        Gs = self._gram_from_tri(S[:, c])
                        IY, IP = self.IY, self.IP
                        tss = Gs[IY, IY] - Gs[0, IY] ** 2 / Gs[0, 0]
                        _, rssC = ols_from_gram(Gs, self.diag_cols, IY)
                        _, rssF = ols_from_gram(Gs, self.diag_cols + [IP], IY)
                        out[r, j, 0] = (rssC - rssF) / tss
                        out[r, j, 1] = Wc[c] / Wn[c]
            out[~np.repeat(self.diag_an[..., None], 2, 2)] = np.nan
            return out
        out = np.full((R, 4, 3), np.nan)
        p = inter["p"]
        lp = np.log(p / (1 - p))
        for r in range(R):
            o, starts, gc = self.diag_sort[r]
            out[r, :, 0] = L.grouped_auc(o, starts, gc, y, w, 4)
        if inter["m0_ok"]:
            so = np.zeros((R, 4)); se = np.zeros((R, 4))
            for r in range(R):
                c = self.diag_codes[r]
                so[r] = np.bincount(c, weights=w * y, minlength=4)
                se[r] = np.bincount(c, weights=w * p, minlength=4)
            out[:, :, 1] = np.log(so / se)
            # 校準斜率:分批把多個分割攤平成 (分割, 組) 的群,一次向量化 Newton
            warm = self.diag_warm if self.diag_warm is not None else np.tile([0.0, 1.0], (R * 4, 1))
            bet = np.full((R * 4, 2), np.nan)
            for r0 in range(0, R, chunk):
                rs = np.arange(r0, min(R, r0 + chunk))
                gid = (np.arange(len(rs))[:, None] * 4 + self.diag_codes[rs]).ravel().astype(np.int64)
                Gc = 4 * len(rs)
                X = np.column_stack([np.ones(len(gid)), np.tile(lp, len(rs))])
                act = self.diag_an[rs].ravel().copy()
                b, ok = L.grouped_logit(gid, Gc, X, np.tile(y, len(rs)), np.tile(w, len(rs)), np.zeros(len(gid)),
                                        np.where(np.isfinite(warm[4 * r0:4 * r0 + Gc]), warm[4 * r0:4 * r0 + Gc], [0.0, 1.0]), act)
                bet[4 * r0:4 * r0 + Gc] = b
            if self.diag_warm is None:
                self.diag_warm = bet.copy()
            out[:, :, 2] = bet[:, 1].reshape(R, 4)
        out[~np.repeat(self.diag_an[..., None], 3, 2)] = np.nan
        return out
