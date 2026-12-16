#!/usr/bin/env python3
"""第 10 節敏感度分析的彙總(讀 run_variant 的輸出;只產生彙總表)。

輸出(03_中間結果/sensitivity/):
  summary_vs_main.csv        每個變體 × 性狀 × 分數 × 面向 × 子群 × 指標:主分析值與 95% CI(1,000 次)、
                             變體值與 95% CI(200 次)、差(變體 − 主分析)、變體的人數與狀態
  pairs_10_2.csv             10.2 (i)–(iii) 兩組之間的差(A − B)與 95% CI(兩組各自重抽,第 b 次配對;兩組樣本不重疊)
  fold_alt_E2_E4.csv         10.7 另一組折別的 E2、E4(summary_vs_main 的子集)
  boot1000_vs_2000.csv       10.7 先導性狀:同一點估計下 1,000 次與 2,000 次重抽的 CI 與寬度比
  match_rate_vs_accuracy.csv 10.3 各分數 S 的加權比對率(依晶片)× 全體準確度(主分析)——作圖用
  not_applicable.csv         不適用或不執行的組合與原因
  check_main_consistency.csv 主設定變體與主分析的一致性(點估計差、重抽值差)
用法:sensitivity_summary.py [--synthetic]
"""
import os
import sys
import glob
import json
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_lib as L  # noqa: E402
import variants as V  # noqa: E402
import report as RP  # noqa: E402

SENS_MID = os.path.join(L.C.MID, "sensitivity")
SENS_DER = os.path.join(L.C.DERIVED, "sensitivity")
KEY = ["trait", "score", "facet", "subgroup", "metric"]
E2E4 = ["cov90", "log_oe", "oe", "cal_slope"]


def main_est(pre):
    # 只取正式檔名 [SYNTH_]<trait>__<PGS 編號>__estimates.csv。舊寫法以「__」出現兩次判斷,會把帶標記的
    # 檔(例如隨機四組診斷重跑的 <trait>__<PGS>_diag4__estimates.csv)也讀進來,使主分析值重複、合併後出現重複列
    import re
    pat = re.compile(r"^" + re.escape(pre) + r"[a-z0-9]+__PGS\d+__estimates\.csv$")
    fs = [f for f in glob.glob(os.path.join(L.OUT_DEV if pre else L.OUT_REAL, "*__estimates.csv")) if pat.match(os.path.basename(f))]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    pre = L.SYNTH_PREFIX if a.synthetic else ""
    M = main_est(pre)
    M = M[KEY + ["n", "estimate", "ci_lo", "ci_hi", "status"]].rename(
        columns={"n": "main_n", "estimate": "main_est", "ci_lo": "main_lo", "ci_hi": "main_hi", "status": "main_status"})
    rows, na = [], []
    for v in V.VARIANTS:
        for mf in sorted(glob.glob(os.path.join(SENS_MID, v, f"{pre}*__meta.json"))):
            if not a.synthetic and os.path.basename(mf).startswith("SYNTH_"):
                continue
            m = json.load(open(mf, encoding="utf-8"))
            if m.get("status") != "完成":
                na.append(dict(variant=v, sec=V.VARIANTS[v]["sec"], trait=m["trait"], score=m["score"],
                               status=m.get("status"), reason=m.get("reason")))
                continue
            e = pd.read_csv(mf.replace("__meta.json", "__estimates.csv"))
            e = e[KEY + ["n", "estimate", "ci_lo", "ci_hi", "n_boot_ok", "status", "reason"]].rename(
                columns={"n": "var_n", "estimate": "var_est", "ci_lo": "var_lo", "ci_hi": "var_hi", "status": "var_status",
                         "reason": "var_reason", "n_boot_ok": "var_n_boot_ok"})
            e = e.merge(M, on=KEY, how="left", validate="one_to_one")
            e.insert(0, "variant", v)
            e.insert(1, "sec", V.VARIANTS[v]["sec"])
            e.insert(2, "variant_desc", V.VARIANTS[v].get("desc", ""))
            e["diff_var_minus_main"] = e.var_est - e.main_est
            e["var_nboot"] = m["nboot"]
            e["score_tag"] = (m.get("score_source") or {}).get("tag") if isinstance(m.get("score_source"), dict) else m.get("score_source")
            rows.append(e)
    S = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    os.makedirs(SENS_MID, exist_ok=True)
    def out(df, nm):
        chk = df.rename(columns={"var_n": "n"}).drop(columns=["main_n"], errors="ignore")
        if RP.scan_mask(chk) or RP.scan_mask(df[["main_n"]].rename(columns={"main_n": "n"})):
            raise RuntimeError(f"遮蔽掃描失敗:{nm}")
        df.to_csv(os.path.join(SENS_MID, pre + nm), index=False, encoding="utf-8", lineterminator="\n")
    if len(S):
        out(S, "summary_vs_main.csv")
        out(S[(S.variant == "fold_alt") & S.metric.isin(E2E4)], "fold_alt_E2_E4.csv")
    pd.DataFrame(na).to_csv(os.path.join(SENS_MID, pre + "not_applicable.csv"), index=False)
    # ---------------- 10.2 兩組之間的差
    prs = []
    pairs = sorted({vv["pair"] for vv in V.VARIANTS.values() if vv.get("pair")})
    for pr in pairs:
        va, vb = pr.split("-")
        for fa in sorted(glob.glob(os.path.join(SENS_DER, va, f"{pre}*__boot.npz"))):
            if not a.synthetic and os.path.basename(fa).startswith("SYNTH_"):
                continue
            fb = fa.replace(os.sep + va + os.sep, os.sep + vb + os.sep)
            if not os.path.exists(fb):
                continue
            A, B = np.load(fa), np.load(fb)
            trait, score = os.path.basename(fa).replace(pre, "").split("__")[:2]
            ea = pd.read_csv(os.path.join(SENS_MID, va, os.path.basename(fa).replace("__boot.npz", "__estimates.csv")))
            eb = pd.read_csv(os.path.join(SENS_MID, vb, os.path.basename(fb).replace("__boot.npz", "__estimates.csv")))
            sa = ea.set_index(["facet", "subgroup", "metric"]).status
            sb = eb.set_index(["facet", "subgroup", "metric"]).status
            nb = min(A["theta"].shape[0], B["theta"].shape[0])
            ms = list(A["metrics"])
            for gi, (fac, sub) in enumerate(zip(A["facets"], A["subgroups"])):
                for j, met in enumerate(ms):
                    if sa.get((fac, sub, met)) != "可分析" or sb.get((fac, sub, met)) != "可分析":
                        continue
                    dpt = A["point"][gi, j] - B["point"][gi, j]
                    dr = A["theta"][:nb, gi, j] - B["theta"][:nb, gi, j]
                    lo, hi, nok = (np.nan, np.nan, 0)
                    r = dr[np.isfinite(dr)]
                    if len(r):
                        lo, hi, nok = float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5)), len(r)
                    prs.append(dict(pair=pr, sec=V.VARIANTS[va]["sec"], group_a=va, group_b=vb, trait=trait, score=score,
                                    facet=fac, subgroup=sub, metric=met, est_a=A["point"][gi, j], est_b=B["point"][gi, j],
                                    diff_a_minus_b=dpt, lo=lo, hi=hi, n_boot_ok=nok))
    if prs:
        pd.DataFrame(prs).to_csv(os.path.join(SENS_MID, pre + "pairs_10_2.csv"), index=False, encoding="utf-8", lineterminator="\n")
    # ---------------- 10.7 1,000 對 2,000 次
    if len(S) and (S.variant == "boot2000").any():
        b2 = S[S.variant == "boot2000"].copy()
        b2["width_1000"] = b2.main_hi - b2.main_lo
        b2["width_2000"] = b2.var_hi - b2.var_lo
        b2["width_ratio_2000_over_1000"] = b2.width_2000 / b2.width_1000
        b2 = b2[KEY + ["main_est", "var_est", "main_lo", "main_hi", "var_lo", "var_hi", "width_1000", "width_2000",
                       "width_ratio_2000_over_1000"]].rename(columns={"main_lo": "lo_1000", "main_hi": "hi_1000",
                                                                       "var_lo": "lo_2000", "var_hi": "hi_2000"})
        b2.to_csv(os.path.join(SENS_MID, pre + "boot1000_vs_2000.csv"), index=False, encoding="utf-8", lineterminator="\n")
    # ---------------- 10.3 比對率 × 全體準確度
    mr = []
    for tag, m in V.match_report():
        for _, r in m.iterrows():
            mr.append(dict(score_tag=tag, score=r.pgs_id, chip=r.chip, category=r.category, wprop_S=r.wprop_S,
                           prop_S=r.prop_S, wprop_S_info03=r.wprop_S_info03, wprop_S_info09=r.wprop_S_info09,
                           wprop_S_chipmax=r.wprop_S_chipmax, low_match_flag=r.low_match_flag))
        break                                        # 只用第一個存在的(all 優先,其次 pilot)
    if mr and len(M):
        mr = pd.DataFrame(mr)
        acc = M[(M.facet == "全體") & M.metric.isin(["inc_r2", "auc"])][["trait", "score", "metric", "main_est", "main_lo", "main_hi"]]
        mr = mr.merge(acc, on="score", how="inner").rename(columns={"metric": "accuracy_metric", "main_est": "accuracy",
                                                                    "main_lo": "acc_lo", "main_hi": "acc_hi"})
        mr.to_csv(os.path.join(SENS_MID, pre + "match_rate_vs_accuracy.csv"), index=False, encoding="utf-8", lineterminator="\n")
    # ---------------- 主設定變體的一致性
    ck = []
    if len(S) and (S.variant == "main").any():
        mm = S[S.variant == "main"]
        for (t, s_), g in mm.groupby(["trait", "score"]):
            pv = g[(g.var_status == "可分析")]
            fb = os.path.join(SENS_DER, "main", f"{pre}{t}__{s_}__boot.npz")
            fm = os.path.join(L.DER_DEV if a.synthetic else L.DER_REAL, f"{pre}{t}__{s_}__boot.npz")
            dmax = np.nan
            if os.path.exists(fb) and os.path.exists(fm):
                x, y = np.load(fb)["theta"], np.load(fm)["theta"][:np.load(fb)["theta"].shape[0]]
                dmax = float(np.nanmax(np.abs(x - y)))
            ck.append(dict(trait=t, score=s_, n_cells=len(pv), max_abs_point_diff=float(np.nanmax(np.abs(pv.diff_var_minus_main))),
                           max_abs_boot_diff_first_reps=dmax))
        pd.DataFrame(ck).to_csv(os.path.join(SENS_MID, pre + "check_main_consistency.csv"), index=False)
    print(f"變體結果 {len(rows)} 組;不適用 {len(na)};10.2 配對差 {len(prs)} 列")


if __name__ == "__main__":
    main()
