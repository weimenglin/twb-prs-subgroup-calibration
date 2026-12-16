#!/usr/bin/env python3
"""Codex 第二次審查後的事後檢核(全部標為事後;不改動任何既有結果與判讀)。

子命令(輸出到 03_中間結果/analysis/,檔名 posthoc_ 前綴;F 項輸出到 03_中間結果/sensitivity/):
  failfrac   A:5% 失敗門檻的浮點邊界——掃描既有 heterogeneity 檔、diag 結果與敏感度估計的失敗比例
  kin        B:10.6(i) 親屬配對檔的涵蓋與對應步驟彙總(不含身分資訊)
  centering  C:E4(校準斜率、log(O/E))與 E2(90% 覆蓋率)在三種同步區間中心下的判讀比較;校準斜率的 bootstrap 偏移
  fixedm0    C:偏移來源檢驗——t2d × PGS003728,M0 不重擬合(預測值固定)只重抽評估個案的全體校準斜率分布
  covcells   D:純共變項模型與 M0 的逐格對照與摘要
  rint       E:秩轉常態「折內轉換」對主要子群覆蓋率的影響(先導三個性狀的代表分數)
  manifest   F:敏感度批次的執行清單與對帳
用法:posthoc_review2.py <子命令>
"""
import os
import sys
import re
import glob
import json
import argparse

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import an_lib as L  # noqa: E402
import infer as I  # noqa: E402

OUT = L.OUT_REAL
SENS = os.path.join(L.C.MID, "sensitivity")


def wcsv(df, name, d=OUT):
    from report import scan_mask
    if scan_mask(df):
        raise RuntimeError(f"遮蔽掃描失敗:{name}")
    p = os.path.join(d, name)
    df.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")
    print("寫出", p, len(df), "列")
    return p


def main_files(kind):
    return sorted(f for f in glob.glob(os.path.join(OUT, f"*__PGS*__{kind}.csv"))
                  if re.match(r"^[a-z0-9]+__PGS\d+__" + kind + r"\.csv$", os.path.basename(f)))


# ====================================================================== A
def cmd_failfrac(a):
    rows = []
    H = pd.concat([pd.read_csv(f) for f in main_files("heterogeneity")], ignore_index=True)
    H = H[H.fail_frac.notna()]
    B = 1000
    nf = np.round(H.fail_frac * B).astype(int)
    old_untestable = (1 - (B - nf) / B) > 0.05
    new_untestable = nf * 100 > 5 * B
    rows.append(dict(source="主分析 heterogeneity(69 個分數)", n_tests=len(H), max_fail_frac=float(H.fail_frac.max()),
                     n_fail_frac_gt0=int((H.fail_frac > 0).sum()), n_between_4_and_6pct=int(((nf >= 40) & (nf <= 60)).sum()),
                     n_exactly_5pct=int((nf == 50).sum()), n_status_changed_by_fix=int((old_untestable != new_untestable).sum()),
                     n_untestable_in_file=int(H.test_status.astype(str).str.startswith("無法檢定(>5%").sum())))
    # 隨機四組診斷:判定只影響「無法檢定」的計數;以 n_untestable 檢查
    dg = os.path.join(OUT, "inference_diag4_diag_random4_all.csv")
    if os.path.exists(dg):
        d = pd.read_csv(dg)
        rows.append(dict(source="隨機四組診斷(inference_diag4_diag_random4_all.csv)", n_tests=int(d.n_tested.sum()),
                         max_fail_frac=np.nan, n_untestable_in_file=int(d.n_untestable.sum()),
                         note="逐分割的失敗比例未存檔;舊寫法只可能把恰好 5% 誤判為無法檢定,檔內無法檢定數為 0,所以修正不影響"))
    # diag 重跑的主分析重抽值(與主分析相同的重抽序列)
    for f in sorted(glob.glob(os.path.join(L.DER_REAL, "*_diag4__boot.npz"))):
        z = np.load(f)
        th = z["theta"]
        fail = (~np.isfinite(th)).sum(0)
        an = np.isfinite(z["point"])
        rows.append(dict(source=f"隨機四組診斷重跑的主分析重抽值 {os.path.basename(f)}",
                         n_tests=np.nan, max_fail_frac=float(fail[an].max() / th.shape[0]) if an.any() else np.nan,
                         note="每個子群 × 指標的重抽失敗比例最大值"))
    # 敏感度:不做檢定;報 CI 的失敗比例
    S = []
    for f in glob.glob(os.path.join(SENS, "*", "*__estimates.csv")):
        if os.path.basename(f).startswith("SYNTH_"):
            continue
        m = json.load(open(f.replace("__estimates.csv", "__meta.json"), encoding="utf-8"))
        e = pd.read_csv(f, usecols=["status", "n_boot_ok"])
        e = e[e.status == "可分析"]
        S.append(1 - e.n_boot_ok / m["nboot"])
    if S:
        s = pd.concat(S)
        rows.append(dict(source="敏感度變體(估計值的 CI;不做檢定)", n_tests=0, max_fail_frac=float(s.max()),
                         n_fail_frac_gt0=int((s > 0).sum()), n_between_4_and_6pct=int(((s >= 0.04) & (s <= 0.06)).sum()),
                         note="敏感度不做異質性檢定,5% 規則不適用"))
    wcsv(pd.DataFrame(rows), "posthoc_check_failfrac_boundary.csv")


# ====================================================================== B
def cmd_kin(a):
    import variants as V
    base = L.read_base(pop="in_pop_norelate", extra=["in_unrelated", "dual_chip"])
    lab, info, steps = V.relative_clusters(base, return_steps=True)
    sizes = np.bincount(lab)
    rel = ~base.in_unrelated.astype(bool).values
    covered = rel & (sizes[lab] > 1)
    bins = [(1, 1, "1"), (2, 2, "2"), (3, 5, "3–5"), (6, 10, "6–10"), (11, 10 ** 9, ">10")]
    rows = [dict(item="不去親緣母群人數", value=len(base)),
            dict(item="官方 kinship 列為親屬者(in_unrelated = False)", value=int(rel.sum())),
            dict(item="其中出現在配對檔(屬於 ≥2 人群集)", value=int(covered.sum())),
            dict(item="涵蓋率", value=round(covered.sum() / rel.sum(), 6)),
            dict(item="未涵蓋者(當成各自獨立的群集)", value=int(rel.sum() - covered.sum())),
            dict(item="不在官方 kinship 清單但出現在配對檔者", value=int((~rel & (sizes[lab] > 1)).sum())),
            dict(item="配對檔列數", value=info["n_pairs_file"]),
            dict(item="兩人都在母群的配對數", value=info["n_pairs_both_in_pop"]),
            dict(item="群集數", value=info["n_clusters"])]
    for lo, hi, nm in bins:
        rows.append(dict(item=f"大小 {nm} 的群集數", value=int(((sizes >= lo) & (sizes <= hi)).sum())))
    rows.append(dict(item="最大群集人數", value=int(sizes.max())))
    rows += [dict(item=f"ID 對應步驟:{k}", value=v) for k, v in steps]
    # 同一群集是否同折(與 variants.build 相同的分折程式)
    d, inf2, _ = V.build("norelate", "height", "PGS019823")
    pos = pd.Series(np.arange(len(base)), index=base.geno_id.values)
    cl = lab[pos.reindex(d["geno_id"]).values]
    same = pd.DataFrame(dict(cl=cl, f=d["fold"])).groupby("cl").f.nunique()
    rows.append(dict(item="檢核:同一群集的人都在同一折(身高分析樣本)", value=bool((same == 1).all())))
    rows.append(dict(item="備援規則(事後明訂):涵蓋率 ≥ 95% 才用群集分折與重抽,否則只報 E1、E3",
                     value=f"本次 {covered.sum() / rel.sum():.4f} ≥ 0.95,採群集分折與重抽(與已跑結果相同)"))
    df = pd.DataFrame(rows)
    df["value"] = df.value.astype(str)
    wcsv(df, "posthoc_kin_pairs_coverage.csv")


# ====================================================================== C
RANGE = {"cov90": (0.88, 0.92), "oe": (0.90, 1.10), "cal_slope": (0.90, 1.10)}


def classify(lo, hi, lo_r, hi_r, all_an):
    lo, hi = np.asarray(lo), np.asarray(hi)
    low, high = hi < lo_r, lo > hi_r
    if low.any() or high.any():
        return "校準不良", ";".join(("偏低" if l_ else "偏高") for l_, h_ in zip(low, high) if l_ or h_)
    if all_an and ((lo >= lo_r) & (hi <= hi_r)).all():
        return "可接受", ""
    return "無法判定", ""


def cmd_centering(a):
    from aggregate_inference import representative
    sel = L.selected_scores()
    rep = representative(sel)
    rows, shift = [], []
    for f in main_files("estimates"):
        trait, score = os.path.basename(f).split("__")[:2]
        tt = L.trait_type(trait)
        z = np.load(os.path.join(L.DER_REAL, f"{trait}__{score}__boot.npz"))
        ms = list(z["metrics"])
        e = pd.read_csv(f)
        mets = ["cov90"] if tt == "quant" else ["log_oe", "cal_slope"]
        for facet in L.PRIMARY_FACETS:
            for m in mets:
                ef = e[(e.facet == facet) & (e.metric == m)]
                levels = list(ef.subgroup)
                gi = [i for i, (fa, s) in enumerate(zip(z["facets"], z["subgroups"])) if fa == facet and s in levels]
                an = [s for s in levels if (ef.set_index("subgroup").status[s] == "可分析")]
                gi = [i for i in gi if z["subgroups"][i] in an]
                all_an = len(an) == len(levels)
                if not gi:
                    continue
                j = ms.index(m)
                th = z["point"][gi, j]
                R = z["theta"][:, gi, j]
                ok = np.all(np.isfinite(R), 1)
                R = R[ok]
                se = R.std(0, ddof=1)
                mb = R.mean(0)
                t = np.max(np.abs(R - th) / se, 1)
                c = float(np.percentile(t, 95))                   # 現行:中心化於點估計的 max-|t| 臨界值
                centers = {"(i) 現行:θ̂": th, "(ii) 偏誤校正:2θ̂ − mean(θ*)": 2 * th - mb, "(iii) mean(θ*)": mb}
                key = "oe" if m == "log_oe" else m
                res = {}
                for lab_, cen in centers.items():
                    lo, hi = cen - c * se, cen + c * se
                    if m == "log_oe":
                        lo, hi = np.exp(lo), np.exp(hi)
                    res[lab_] = classify(lo, hi, *RANGE[key], all_an)
                vals = list(res.values())
                rows.append(dict(trait=trait, score=score, ttype=tt, representative=rep.get(trait) == score, facet=facet,
                                 endpoint={"cov90": "E2 90% 覆蓋率", "log_oe": "E4 O/E", "cal_slope": "E4 校準斜率"}[m],
                                 k=len(gi), all_required_analyzable=all_an, crit=c,
                                 **{f"judgment {k_}": v[0] for k_, v in res.items()},
                                 **{f"direction {k_}": v[1] for k_, v in res.items()},
                                 changed_ii=vals[1][0] != vals[0][0], changed_iii=vals[2][0] != vals[0][0]))
                if m == "cal_slope" and facet == L.PRIMARY_FACETS[0]:
                    pass
        if tt == "binary":
            j = ms.index("cal_slope")
            st = e[e.metric == "cal_slope"].set_index(["facet", "subgroup"]).status
            for i, (fa, s) in enumerate(zip(z["facets"], z["subgroups"])):
                if fa not in ["全體"] + L.PRIMARY_FACETS or st.get((fa, s)) != "可分析":
                    continue
                r = z["theta"][:, i, j]
                r = r[np.isfinite(r)]
                pt = z["point"][i, j]
                lo, hi = np.percentile(r, [2.5, 97.5])
                shift.append(dict(trait=trait, score=score, facet=fa, subgroup=s, point=pt, boot_mean=r.mean(),
                                  shift=r.mean() - pt, boot_sd=r.std(ddof=1), shift_over_sd=(r.mean() - pt) / r.std(ddof=1),
                                  pct_lo=lo, pct_hi=hi, point_outside_pct_ci=bool(pt < lo or pt > hi)))
    D = pd.DataFrame(rows)
    NOTE = ("中心敏感度檢查(固定半寬):三種區間都使用原本中心化 max-|t| 的臨界值與 bootstrap 標準誤,"
            "半寬不變,只移動中心;不是重新建構的區間")
    D["method_note"] = NOTE
    wcsv(D, "posthoc_e4_e2_judgment_alt_centering.csv")
    # 摘要
    summ = []
    D["ep_class"] = np.where(D.endpoint.str.startswith("E2"), "E2", "E4")
    for scope, dd in (("代表分數", D[D.representative]), ("全部分數", D)):
        for ep, g in dd.groupby("endpoint"):
            for alt in ("(ii) 偏誤校正:2θ̂ − mean(θ*)", "(iii) mean(θ*)"):
                ch = g[g[f"judgment {alt}"] != g["judgment (i) 現行:θ̂"]]
                summ.append(dict(scope=scope, endpoint=ep, alternative=alt, n_cells=len(g), n_changed=len(ch),
                                 changes="; ".join(f"{r.trait}/{r.score}/{r.facet}:{r['judgment (i) 現行:θ̂']}→{r[f'judgment {alt}']}"
                                                   for _, r in ch.iterrows())))
    # E4 合併(代表分數 12 格)
    rp = D[D.representative & (D.ep_class == "E4")]
    for alt in ("(i) 現行:θ̂", "(ii) 偏誤校正:2θ̂ − mean(θ*)", "(iii) mean(θ*)"):
        comb = rp.groupby(["trait", "facet"])[f"judgment {alt}"].apply(
            lambda s: "校準不良" if (s == "校準不良").any() else ("可接受" if (s == "可接受").all() else "無法判定"))
        rp_comb = comb.rename(alt)
        if alt.startswith("(i)"):
            base_comb = rp_comb
        else:
            ch = rp_comb[rp_comb != base_comb]
            summ.append(dict(scope="代表分數", endpoint="E4 合併(O/E 與斜率)", alternative=alt, n_cells=len(rp_comb),
                             n_changed=len(ch), changes="; ".join(f"{t}/{f}:{base_comb[(t, f)]}→{v}" for (t, f), v in ch.items())))
    S_ = pd.DataFrame(summ)
    S_["method_note"] = NOTE
    wcsv(S_, "posthoc_e4_e2_judgment_alt_centering_summary.csv")
    wcsv(pd.DataFrame(shift), "posthoc_cal_slope_bootstrap_shift.csv")


def cmd_fixedm0(a):
    """M0 的折外預測固定(主分析點估計的 oof),只重抽評估個案,重算全體校準斜率(200 次)。
    與主分析(每次重抽都重擬合 M0)比較偏移。"""
    from engine import Engine
    trait, score = "t2d", "PGS003728"
    o = pd.read_parquet(os.path.join(L.DER_REAL, f"{trait}__{score}__oof.parquet"))
    y = pd.read_parquet(L.BASE_PARQUET, columns=["geno_id", trait]).set_index("geno_id")[trait].reindex(o.geno_id.values).values
    lp = o["lp"].values
    n = len(lp)
    X = np.column_stack([np.ones(n), lp])

    def slope(w):
        b, ok = L.grouped_logit(np.zeros(n, dtype=np.int64), 1, X, y, w, np.zeros(n), np.array([[0.0, 1.0]]), np.array([True]))
        return b[0, 1]
    pt = slope(np.ones(n))
    reps = np.array([slope(L.boot_weights(n, b)[0]) for b in range(a.nboot)])
    z = np.load(os.path.join(L.DER_REAL, f"{trait}__{score}__boot.npz"))
    j = list(z["metrics"]).index("cal_slope")
    main_r = z["theta"][:a.nboot, 0, j]
    rows = []
    for lab_, r, p_ in (("主分析:每次重抽都重擬合 M0(前 %d 次)" % a.nboot, main_r, z["point"][0, j]),
                        ("事後:M0 預測固定,只重抽評估個案", reps, pt)):
        lo, hi = np.percentile(r, [2.5, 97.5])
        rows.append(dict(trait=trait, score=score, scheme=lab_, nboot=len(r), point=p_, boot_mean=r.mean(),
                         shift=r.mean() - p_, boot_sd=r.std(ddof=1), shift_over_sd=(r.mean() - p_) / r.std(ddof=1),
                         pct_lo=lo, pct_hi=hi, point_outside_pct_ci=bool(p_ < lo or p_ > hi)))
    wcsv(pd.DataFrame(rows), "posthoc_cal_slope_shift_fixed_m0.csv")


# ====================================================================== D
def cmd_covcells(a):
    """純共變項模型 vs M0 的逐格對照(數量:90% 覆蓋率;二元:O/E 與校準斜率)。一格 = 性狀 × 分數 × 面向 × 子群 × 指標。"""
    from aggregate_inference import representative
    rep = representative(L.selected_scores())
    fmap = {"Overall": "全體", "Sex": "性別", "Age group": "年齡層", "Education": "教育程度", "PC1 quartile": "PC1 四分位"}
    co = pd.read_csv(os.path.join(OUT, "posthoc_covariates_only_calibration.csv"))
    co["facet"] = co.facet.map(fmap)
    co["subgroup"] = co.subgroup.replace({"all": "全體"})
    co["metric_m0"] = co.metric.map({"cov90_covariates_only": "cov90", "oe_covariates_only": "oe",
                                     "cal_slope_covariates_only": "cal_slope"})
    co = co.rename(columns={"estimate": "cov_only", "status": "cov_only_status", "n": "cov_only_n"})
    est = pd.concat([pd.read_csv(f) for f in main_files("estimates")], ignore_index=True)
    est = est[est.metric.isin(["cov90", "oe", "cal_slope"]) & est.facet.isin(["全體"] + L.PRIMARY_FACETS)]
    est = est[["trait", "score", "category", "facet", "subgroup", "metric", "n", "estimate", "status"]].rename(
        columns={"metric": "metric_m0", "estimate": "m0", "status": "m0_status", "n": "m0_n"})
    C = est.merge(co[["trait", "facet", "subgroup", "metric_m0", "cov_only", "cov_only_status", "cov_only_n"]],
                  on=["trait", "facet", "subgroup", "metric_m0"], how="left")
    C["representative"] = C.apply(lambda r: rep.get(r.trait) == r.score, axis=1)
    C["diff_m0_minus_cov_only"] = C.m0 - C.cov_only
    assert not C.duplicated(["trait", "score", "facet", "subgroup", "metric_m0"]).any()
    rng_ = {"cov90": (0.88, 0.92), "oe": (0.90, 1.10), "cal_slope": (0.90, 1.10)}
    for col in ("m0", "cov_only"):
        lo = C.metric_m0.map(lambda m: rng_[m][0]); hi = C.metric_m0.map(lambda m: rng_[m][1])
        C[f"{col}_outside_range"] = (C[col] < lo) | (C[col] > hi)
    wcsv(C, "posthoc_covariates_only_vs_m0_cells.csv")
    S = []
    for scope, d0 in (("代表分數", C[C.representative]), ("全部分數", C)):
        for sub_scope, d1 in (("主要子群(不含全體)", d0[d0.facet != "全體"]), ("全體", d0[d0.facet == "全體"])):
            for m, g in d1.groupby("metric_m0"):
                g = g[(g.m0_status == "可分析") & (g.cov_only_status == "ok") & g.m0.notna() & g.cov_only.notna()]
                ideal = {"cov90": 0.90, "oe": 1.0, "cal_slope": 1.0}[m]
                S.append(dict(scope=scope, cells=sub_scope, metric=m, n_cells=len(g),
                              corr=g.m0.corr(g.cov_only) if len(g) > 2 else np.nan,
                              mean_abs_diff=(g.m0 - g.cov_only).abs().mean(),
                              mean_abs_dev_m0=(g.m0 - ideal).abs().mean(), mean_abs_dev_cov_only=(g.cov_only - ideal).abs().mean(),
                              n_outside_m0=int(g.m0_outside_range.sum()), n_outside_cov_only=int(g.cov_only_outside_range.sum()),
                              n_outside_both=int((g.m0_outside_range & g.cov_only_outside_range).sum())))
    wcsv(pd.DataFrame(S), "posthoc_covariates_only_vs_m0_summary.csv")


# ====================================================================== E
def cmd_rint(a):
    """折內秩轉常態:每個評估折的值只以訓練折(其餘 4 折)的同性別經驗分布轉換
    z = Φ⁻¹(F̂_train(y)),F̂ 以 (訓練中 ≤ y 的人數 − 0.5·同值人數 + 0.5)/(n_train + 1) 計算(避免 0 與 1);
    訓練折的值本身仍用整個訓練部分的秩(與現行相同的 (r − 0.5)/n)。M0 在訓練折上擬合。
    只比較主要子群的 90% 覆蓋率點估計(與現行秩轉常態變體)。"""
    from scipy.stats import norm, rankdata
    from engine import Engine
    import variants as V
    from aggregate_inference import representative
    rep = representative(L.selected_scores())
    rows = []
    for trait in ("height", "bmi", "ldl"):
        score = rep[trait]
        d, info, _ = V.build("rint", trait, score)            # 現行(整個分析樣本內的性別內秩)
        cur = Engine(d).compute(np.ones(d["n"]), point=True)
        d0, _, _ = V.build("main", trait, score)               # 原尺度,同一批人
        assert np.array_equal(d0["geno_id"], d["geno_id"])
        yraw = d0["y"]
        # 折內版本:逐折建立「評估折用訓練分布轉換、訓練折用訓練內秩」的資料,M0 只用訓練折擬合
        cov_alt = {}
        e_all = np.empty(d["n"]); sig_all = np.empty(d["n"])
        for k in range(5):
            tr = d["fold"] != k
            ev = ~tr
            z = np.empty(d["n"])
            for f in (0.0, 1.0):
                m_tr = tr & (d["female"] == f)
                m_ev = ev & (d["female"] == f)
                ytr = np.sort(yraw[m_tr])
                ntr = len(ytr)
                z[m_tr] = norm.ppf((rankdata(yraw[m_tr], method="average") - 0.5) / ntr)
                le = np.searchsorted(ytr, yraw[m_ev], side="right")
                lt = np.searchsorted(ytr, yraw[m_ev], side="left")
                z[m_ev] = norm.ppf((lt + 0.5 * (le - lt) + 0.5) / (ntr + 1))
            dk = dict(d)
            dk["y"] = z
            eng = Engine(dk)
            r = eng.compute(np.ones(d["n"]), point=True)
            e_all[ev] = (z - (r["oof"]["yhat"]))[ev]
            sig_all[ev] = r["oof"]["sigma"][ev]
            # 註:Engine 內部仍做 5 折交叉擬合;評估折 k 的預測來自其餘 4 折擬合的 M0,訓練折的值只用訓練分布 → 符合折內轉換
        cover = np.abs(e_all) <= L.Z90 * sig_all
        for facet in ["全體"] + L.PRIMARY_FACETS:
            code = d["facets"][facet]
            levels = [x for x in L.FACETS if x[0] == facet][0][2]
            for j, lv in enumerate(levels):
                m = code == j
                g = [i for i, gg in enumerate(eng.groups) if gg["facet"] == facet and gg["level"] == lv][0]
                rows.append(dict(trait=trait, score=score, facet=facet, subgroup=lv, n=int(m.sum()),
                                 cov90_rint_current=cur["theta"][g, list(L.METRICS_Q).index("cov90")],
                                 cov90_rint_infold=cover[m].mean()))
    D = pd.DataFrame(rows)
    D["diff_infold_minus_current"] = D.cov90_rint_infold - D.cov90_rint_current
    D.loc[D.n < L.C.MIN_CELL, ["cov90_rint_current", "cov90_rint_infold", "diff_infold_minus_current"]] = np.nan
    D["n"] = D.n.map(L.mask_count)
    wcsv(D, "posthoc_rint_infold_check.csv")
    print("最大 |差| =", np.nanmax(np.abs(D.diff_infold_minus_current)))


# ====================================================================== F
def cmd_manifest(a):
    import variants as V
    logs = a.logs or [os.path.expanduser("~/twb_work/logs/sens_batch_all.out"), os.path.expanduser("~/twb_work/logs/sens_batch_all2.out")]
    missing_logs = [lg for lg in logs if not os.path.exists(lg)]
    pat = re.compile(r"\[sens\] (\d+)/(\d+) (\w+?)__([a-z0-9]+)__(PGS\d+) rc=(-?\d+)")
    runs = []
    for i, lg in enumerate(logs):
        if not os.path.exists(lg):
            continue
        hdr = None
        for line in open(lg, encoding="utf-8", errors="replace"):
            if hdr is None:
                mh = re.search(r"\[sens\] (\d+) 個工作", line)
                if mh:
                    hdr = int(mh.group(1))
            m = pat.search(line)
            if m:
                runs.append(dict(log=os.path.basename(lg), log_total_jobs=hdr, variant=m.group(3), trait=m.group(4),
                                 score=m.group(5), rc=int(m.group(6))))
    R = pd.DataFrame(runs)
    sel = L.selected_scores()
    rows = []
    for v, spec in V.VARIANTS.items():
        for _, r in sel.iterrows():
            mf = os.path.join(SENS, v, f"{r.trait_key}__{r.pgs_id}__meta.json")
            ok, why = V.applicable(v, r.trait_key, r.pgs_id)
            meta = json.load(open(mf, encoding="utf-8")) if os.path.exists(mf) else None
            rr = R[(R.variant == v) & (R.trait == r.trait_key) & (R.score == r.pgs_id)] if len(R) else R
            if meta and meta.get("status") == "完成":
                st, rs = "完成", ""
            elif meta and meta.get("status") == "不適用":
                st, rs = "不適用", meta.get("reason", "")
            elif not ok:
                st, rs = "不適用(未寫 meta)", why
            elif v == "main":
                st, rs = "依設計未跑", "主設定一致性檢查只對各性狀的代表分數執行"
            elif spec.get("only_traits"):
                st, rs = "依設計未跑", "只對先導性狀執行"
            else:
                st, rs = "缺結果", "應執行但無結果檔"
            rows.append(dict(variant=v, sec=spec["sec"], trait=r.trait_key, score=r.pgs_id, status=st, reason=rs,
                             has_estimates=os.path.exists(mf.replace("__meta.json", "__estimates.csv")),
                             n_log_entries=len(rr), log_rc=";".join(map(str, rr.rc)) if len(rr) else "",
                             logs=";".join(rr.log) if len(rr) else ""))
    M = pd.DataFrame(rows)
    wcsv(M, "execution_manifest.csv", SENS)
    rec = []
    tot = M.groupby("status").size().to_dict()
    for k_, v_ in tot.items():
        rec.append(dict(item=f"執行清單:狀態 = {k_}", count=v_))
    rec.append(dict(item="執行清單:變體 × 分數 總格數(22 個變體 × 69)", count=len(M)))
    done = M[M.status == "完成"]
    rec.append(dict(item="完成 = 表 S13 的組合數(PGS ID × Variant 去重;含 main 與 boot2000)", count=len(done)))
    rec.append(dict(item="表 S13 之中:main(主設定一致性檢查)", count=int((done.variant == "main").sum())))
    rec.append(dict(item="表 S13 之中:boot2000(10.7 的 2,000 次重抽先導診斷)", count=int((done.variant == "boot2000").sum())))
    rec.append(dict(item="表 S13 之中:扣除 main 與 boot2000 之後的其他變體",
                    count=int(((done.variant != "main") & (done.variant != "boot2000")).sum())))
    rec.append(dict(item="狀態以結果資料夾(meta.json)為準;批次記錄只用於對帳", count=np.nan))
    for lg in missing_logs:
        rec.append(dict(item=f"找不到批次記錄 {lg}(清單仍以結果資料夾產生)", count=np.nan))
    if len(R):
        for lg, g in R.groupby("log"):
            rec.append(dict(item=f"批次記錄 {lg}:宣告的工作數", count=int(g.log_total_jobs.iloc[0])))
            rec.append(dict(item=f"批次記錄 {lg}:成功返回的工作數(rc = 0)", count=int((g.rc == 0).sum())))
            rec.append(dict(item=f"批次記錄 {lg}:失敗的工作行(rc ≠ 0)", count=int((g.rc != 0).sum())))
            gg = g[g.rc == 0].merge(M[["variant", "trait", "score", "status"]], on=["variant", "trait", "score"], how="left")
            for st, n in gg.status.value_counts().items():
                rec.append(dict(item=f"批次記錄 {lg}:rc = 0 的工作中,目前狀態 = {st}", count=int(n)))
        last = R.drop_duplicates(["variant", "trait", "score"], keep="last")
        rec.append(dict(item="兩份批次記錄合併後的相異 變體 × 分數", count=len(last)))
    wcsv(pd.DataFrame(rec), "execution_reconciliation.csv", SENS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["failfrac", "kin", "centering", "fixedm0", "covcells", "rint", "manifest"])
    ap.add_argument("--nboot", type=int, default=200)
    ap.add_argument("--logs", nargs="*", default=None,
                    help="manifest:敏感度批次記錄的路徑(可多個,依執行順序);預設為 ~/twb_work/logs/sens_batch_all.out 與 sens_batch_all2.out")
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
