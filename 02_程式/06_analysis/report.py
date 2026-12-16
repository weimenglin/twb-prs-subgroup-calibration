#!/usr/bin/env python3
"""由點估計與 bootstrap 重抽值建立長格式彙總表(含遮蔽)。"""
import numpy as np
import pandas as pd

import an_lib as L
import infer as I
from engine import MQ, MB

REL_DENOM = {"inc_r2": "全體增量 R²", "auc": "全體 AUC − 0.5"}


def _names(tt):
    return MQ if tt == "quant" else MB


def _meta(tt):
    return L.METRICS_Q if tt == "quant" else L.METRICS_B


def count_columns(eng, frozen=None):
    """每個子群的 n、病例、對照,經面向內次級遮蔽後的值("<10" 或整數)。回傳 list[dict]。
    規則:(1) <10 遮蔽;(2) 凍結表(資料角色 all)已公開為 "<10" 的格也遮蔽(取兩者較保守者);
    (3) 二元性狀的病例與對照同進退(n = 病例 + 對照);(4) 差分保護:面向內「總和 = 各子群 + 該面向缺失者」,
    若只剩一個隱藏格(且它需要保護),再遮蔽一個最小的公開子群;該面向無缺失者時缺失格視為已知的 0。
    重複到穩定。"""
    groups = eng.groups
    out = [dict() for _ in groups]
    keys = ["n"] + (["cases", "controls"] if eng.tt == "binary" else [])
    for name, g0, g1 in eng.facet_slices:
        idx = list(range(g0, g1))
        k = len(idx)
        vals = {key: np.array([groups[g][key] for g in idx]) for key in keys}
        hid = {key: vals[key] < L.C.MIN_CELL for key in keys}
        if frozen:
            for i, g in enumerate(idx):
                fz = frozen.get((groups[g]["facet"], groups[g]["level"]), {})
                for key in keys:
                    if fz.get(key) == L.LT10:
                        hid[key][i] = True
        if name != "全體":
            aux_n = groups[g0].get("facet_missing_n", 0)
            aux = {key: groups[0][key] - vals[key].sum() for key in keys}
            aux_hidden = aux_n > 0
            changed = True
            while changed:
                changed = False
                if eng.tt == "binary":
                    h = hid["cases"] | hid["controls"]
                    if (h != hid["cases"]).any() or (h != hid["controls"]).any():
                        hid["cases"], hid["controls"] = h.copy(), h.copy()
                        changed = True
                for key in keys:
                    nh = int(hid[key].sum()) + int(aux_hidden)
                    need = hid[key].any() or (aux_hidden and 0 < aux[key] < L.C.MIN_CELL)
                    if nh == 1 and need:
                        cand = [i for i in range(k) if not hid[key][i]]
                        if cand:
                            j = min(cand, key=lambda i: (vals[key][i], i))
                            hid[key][j] = True
                            changed = True
        elif eng.tt == "binary":
            h = hid["cases"] | hid["controls"]
            hid["cases"], hid["controls"] = h, h
        for i, g in enumerate(idx):
            for key in keys:
                out[g][key] = L.LT10 if hid[key][i] else int(vals[key][i])
    return out


def build_tables(eng, point, reps, dec_point, dec_reps, info):
    tt = eng.tt
    names = _names(tt)
    meta = _meta(tt)
    G = eng.G
    stat, reas = eng.metric_status(point)
    cnt = count_columns(eng, info.get("frozen_counts"))
    head = dict(trait=info["trait"], trait_zh=info.get("trait_zh", ""), ttype=tt, score=info["score"],
                category=info.get("category", ""), synthetic=info.get("synthetic", False))
    # ---------------- 點估計與 95% CI
    rows = []
    for g, gr in enumerate(eng.groups):
        for j, m in enumerate(names):
            ok = stat[g, j] == "可分析"
            lo, hi, nok = I.pct_ci(reps[:, g, j]) if ok else (np.nan, np.nan, 0)
            bb = (float(np.nanmean(reps[:, g, j])) - point[g, j]) if ok and nok else np.nan
            rows.append(dict(**head, facet=gr["facet"], facet_class=gr["fclass"], subgroup=gr["level"], metric=m,
                             metric_zh=meta[m]["zh"], role=meta[m]["role"], **{k: cnt[g].get(k, "") for k in ("n", "cases", "controls")},
                             estimate=point[g, j] if ok else np.nan, ci_lo=lo, ci_hi=hi, n_boot_ok=nok,
                             boot_mean_minus_est=bb,
                             status=stat[g, j], reason=reas[g, j]))
    est = pd.DataFrame(rows)
    # ---------------- 異質性檢定、RR、同步區間
    het, sim = [], []
    for name, g0, g1 in eng.facet_slices:
        if name == "全體":
            continue
        fcls = eng.groups[g0]["fclass"]
        for j, m in enumerate(names):
            if not meta[m]["test"]:
                if meta[m].get("test_na"):
                    het.append(dict(**head, facet=name, facet_class=fcls, metric=m, role=meta[m]["role"], k=np.nan,
                                    test_status=meta[m]["test_na"]))
                continue
            gs = [g for g in range(g0, g1) if stat[g, j] == "可分析"]
            excl = [eng.groups[g]["level"] + f"({stat[g, j]})" for g in range(g0, g1) if stat[g, j] != "可分析"]
            k = len(gs)
            if stat[0, j] == "PRS 效應過弱,未估計" or (k == 0 and all(stat[g, j] == "PRS 效應過弱,未估計" for g in range(g0, g1))):
                het.append(dict(**head, facet=name, facet_class=fcls, metric=m, role=meta[m]["role"], k=0, subgroups="",
                                excluded="、".join(excl), test_status="未估計(PRS 效應過弱)"))
                continue
            th = point[gs, j]
            R = reps[:, gs, j]
            wt = I.wald_test(th, R)
            ov_pt = point[0, j]
            ov_r = reps[:, 0, j]
            # 第 12 節約定:RR 只對 E1(÷ 全體增量 R²)與 E3(÷ 全體 AUC − 0.5);其他指標報絕對全距(最大 − 最小)
            rr = rr_lo = rr_hi = ar = ar_lo = ar_hi = np.nan
            if k >= 2:
                if m in REL_DENOM:
                    off = 0.5 if m == "auc" else 0.0
                    rr = I.rel_range(th, ov_pt - off)
                    rr_lo, rr_hi, _ = I.pct_ci(I.rel_range(R, ov_r - off))
                else:
                    ar = float(th.max() - th.min())
                    ar_lo, ar_hi, _ = I.pct_ci(np.max(R, 1) - np.min(R, 1))
            het.append(dict(**head, facet=name, facet_class=fcls, metric=m, role=meta[m]["role"], k=k,
                            subgroups="、".join(eng.groups[g]["level"] for g in gs), excluded="、".join(excl),
                            T=wt["T"], df=wt["df"], p=wt["p"], test_status=wt["status"], fail_frac=wt["fail_frac"],
                            n_boot_ok=wt["n_boot_ok"], RR=rr, RR_lo=rr_lo, RR_hi=rr_hi,
                            abs_range=ar, abs_range_lo=ar_lo, abs_range_hi=ar_hi))
            labels = [eng.groups[g]["level"] for g in gs]
            # (ii) 各子群的值
            if k >= 1:
                s = I.simultaneous(th, R)
                for i, g in enumerate(gs):
                    sim.append(dict(**head, facet=name, facet_class=fcls, metric=m, group="value", contrast=labels[i],
                                    estimate=th[i], se=s["se"][i], crit=s["crit"], lo=s["lo"][i], hi=s["hi"][i],
                                    n_boot_ok=s["n_boot_ok"]))
                    if m == "log_oe":
                        sim.append(dict(**head, facet=name, facet_class=fcls, metric="oe", group="value", contrast=labels[i],
                                        estimate=np.exp(th[i]), se=np.nan, crit=s["crit"], lo=np.exp(s["lo"][i]),
                                        hi=np.exp(s["hi"][i]), n_boot_ok=s["n_boot_ok"]))
            # (i) 成對差值
            if k >= 2:
                pp = I.pairs(k)
                dpt = np.array([th[a] - th[b] for a, b in pp])
                dr = np.stack([R[:, a] - R[:, b] for a, b in pp], 1)
                s = I.simultaneous(dpt, dr)
                for c, (a, b) in enumerate(pp):
                    sim.append(dict(**head, facet=name, facet_class=fcls, metric=m, group="pair_diff",
                                    contrast=f"{labels[a]} − {labels[b]}", estimate=dpt[c], se=s["se"][c], crit=s["crit"],
                                    lo=s["lo"][c], hi=s["hi"][c], n_boot_ok=s["n_boot_ok"]))
                # E1、E3 的成對相對差值(每次重抽內除以全體值或全體 AUC − 0.5)
                if m in REL_DENOM:
                    off = 0.5 if m == "auc" else 0.0
                    den_pt = ov_pt - off
                    den_r = ov_r - off
                    rpt = dpt / den_pt
                    rr_ = dr / den_r[:, None]
                    s = I.simultaneous(rpt, rr_)
                    for c, (a, b) in enumerate(pp):
                        sim.append(dict(**head, facet=name, facet_class=fcls, metric=m, group="rel_pair_diff",
                                        contrast=f"({labels[a]} − {labels[b]}) / {REL_DENOM[m]}", estimate=rpt[c],
                                        se=s["se"][c], crit=s["crit"], lo=s["lo"][c], hi=s["hi"][c], n_boot_ok=s["n_boot_ok"]))
    het = pd.DataFrame(het)
    sim = pd.DataFrame(sim)
    dec = decile_table(eng, dec_point, dec_reps, info, head, cnt)
    return est, het, sim, dec


def decile_table(eng, dec_point, dec_reps, info, head, cnt=None):
    rows = []
    bins = info["dec_bin"]
    y = eng.y
    dmap = eng.plan.get("dec_map")
    for g, gr in enumerate(eng.groups):
        if not eng.analyzable[g]:
            continue
        idx = eng.sub_idx[g]
        if eng.tt == "binary":
            if dmap is None or dmap[g] is None:
                continue
            slots = dmap[g]
            nslot = int(slots.max()) + 1
            sb = slots[bins[idx]]
            nn = np.bincount(sb, minlength=nslot)
            ca = np.bincount(sb, weights=y[idx], minlength=nslot)
            for s_ in range(nslot):
                dz = [str(k + 1) for k in range(10) if slots[k] == s_]
                lo_o, hi_o, nok = I.pct_ci(dec_reps[:, g, s_, 0])
                lo_e, hi_e, _ = I.pct_ci(dec_reps[:, g, s_, 1])
                masked = nn[s_] < L.C.MIN_CELL or ca[s_] < L.C.MIN_CELL or (nn[s_] - ca[s_]) < L.C.MIN_CELL
                rows.append(dict(**head, facet=gr["facet"], subgroup=gr["level"], bin=s_ + 1, deciles="+".join(dz),
                                 n=L.LT10 if masked else int(nn[s_]), cases=L.LT10 if masked else int(ca[s_]),
                                 observed=np.nan if masked else dec_point[g, s_, 0], obs_lo=np.nan if masked else lo_o,
                                 obs_hi=np.nan if masked else hi_o, expected=np.nan if masked else dec_point[g, s_, 1],
                                 exp_lo=np.nan if masked else lo_e, exp_hi=np.nan if masked else hi_e, n_boot_ok=nok))
        else:
            nn = np.bincount(bins[idx], minlength=10)
            _, hid = L.suppress_facet_counts(len(idx), nn)
            for s_ in range(10):
                masked = bool(hid[s_])
                lo_o, hi_o, nok = I.pct_ci(dec_reps[:, g, s_, 0])
                lo_e, hi_e, _ = I.pct_ci(dec_reps[:, g, s_, 1])
                rows.append(dict(**head, facet=gr["facet"], subgroup=gr["level"], bin=s_ + 1, deciles=str(s_ + 1),
                                 n=L.LT10 if masked else int(nn[s_]), cases="",
                                 observed=np.nan if masked else dec_point[g, s_, 0], obs_lo=np.nan if masked else lo_o,
                                 obs_hi=np.nan if masked else hi_o, expected=np.nan if masked else dec_point[g, s_, 1],
                                 exp_lo=np.nan if masked else lo_e, exp_hi=np.nan if masked else hi_e, n_boot_ok=nok))
    out = pd.DataFrame(rows)
    if cnt is not None and len(out):
        out["n"] = out["n"].astype(object)
        out["cases"] = out["cases"].astype(object)
        # 子群的人數或病例數在 estimates 中被遮蔽時,十分位的人數/病例數也遮蔽(避免加總還原)
        for g, gr in enumerate(eng.groups):
            if any(cnt[g].get(k) == L.LT10 for k in ("n", "cases", "controls")):
                m = (out.facet == gr["facet"]) & (out.subgroup == gr["level"])
                out.loc[m, "n"] = L.LT10
                if eng.tt == "binary":
                    out.loc[m, "cases"] = L.LT10
    return out


COUNT_COLS = ("n", "cases", "controls")


def scan_mask(df):
    """遮蔽掃描:所有計數欄的值只能是 "<10"、空白或 ≥10 的整數。回傳違規列數。"""
    bad = 0
    for c in COUNT_COLS:
        if c not in df.columns:
            continue
        for v in df[c].tolist():
            if v is None or (isinstance(v, float) and np.isnan(v)) or v == "" or v == L.LT10:
                continue
            try:
                if int(float(v)) < L.C.MIN_CELL:
                    bad += 1
            except (TypeError, ValueError):
                bad += 1
    return bad
