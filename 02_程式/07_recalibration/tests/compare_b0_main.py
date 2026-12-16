#!/usr/bin/env python3
"""比對本模組的 B0(8.4 的 M0 折外預測)與主分析引擎(06_analysis)的折外預測。逐人比對,只輸出彙總:
最大絕對差、超過容許值的人數(<10 遮蔽)、雙方人數與交集人數。欄名對不上時只列出兩邊欄名,不印內容。

主引擎檔:~/twb_work/derived/prs_calib/analysis/*__oof.parquet(檔名中含性狀與分數編號)
本模組檔:~/twb_work/derived/prs_calib/recalibration/recal_pred__{trait}__{pgs}.parquet
輸出:03_中間結果/recalibration/b0_vs_main_engine.csv
"""
import os
import sys
import glob
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import rc_common as RC  # noqa: E402

MAIN = os.path.join(RC.C.DERIVED, "analysis")
MINE = RC.der_dir(False)
ID_CAND = ["geno_id", "IID", "iid", "id"]
# 主引擎可能的欄名(依常見寫法猜測;對不上時列出欄名)
PRED_CAND = {"lp": ["lp", "pred", "pred_lp", "yhat", "mu", "m0_pred", "M0_pred", "oof_pred", "oof_lp", "linpred", "eta", "logit"],
             "sigma": ["sigma", "sd", "resid_sd", "m0_sigma", "M0_sigma"],
             "fold": ["fold", "fold5"]}


def pick(names, cands):
    low = {n.lower(): n for n in names}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


def main():
    rows = []
    mine = sorted(glob.glob(os.path.join(MINE, "recal_pred__*.parquet")))
    mains = sorted(glob.glob(os.path.join(MAIN, "*__oof.parquet")))
    for f in mine:
        _, trait, pgs = os.path.basename(f)[:-8].split("__")
        cand = [m for m in mains if pgs in os.path.basename(m) and trait in os.path.basename(m)] or \
               [m for m in mains if pgs in os.path.basename(m)]
        r = dict(性狀=trait, 分數=pgs, 本模組檔=os.path.basename(f))
        if not cand:
            r["結果"] = "主引擎檔尚未出現"
            rows.append(r)
            continue
        if len(cand) > 1:
            r["結果"] = f"多個候選主引擎檔:{[os.path.basename(c) for c in cand]}"
            rows.append(r)
            continue
        mf = cand[0]
        r["主引擎檔"] = os.path.basename(mf)
        names = pq.ParquetFile(mf).schema_arrow.names
        idc, lpc = pick(names, ID_CAND), pick(names, PRED_CAND["lp"])
        if idc is None or lpc is None:
            r["結果"] = "欄名對不上"
            r["主引擎欄名"] = ";".join(names)
            r["本模組欄名"] = ";".join(pq.ParquetFile(f).schema_arrow.names)
            rows.append(r)
            continue
        sgc, fdc = pick(names, PRED_CAND["sigma"]), pick(names, PRED_CAND["fold"])
        a = pd.read_parquet(f)
        b = pd.read_parquet(mf, columns=[c for c in (idc, lpc, sgc, fdc) if c])
        b = b.rename(columns={idc: "geno_id"})
        b["geno_id"] = b.geno_id.astype(str)
        a["geno_id"] = a.geno_id.astype(str)
        m = a.merge(b, on="geno_id", how="inner")
        mycol = "B0_mu" if "B0_mu" in a else "B0_lp"
        d = np.abs(m[mycol].values - m[lpc].values)
        ok = np.isfinite(d)
        r.update(本模組人數=RC.mask_n(len(a)), 主引擎人數=RC.mask_n(len(b)), 交集人數=RC.mask_n(len(m)),
                 比較欄=f"{mycol} vs {lpc}", 最大絕對差=float(np.nanmax(d)) if ok.any() else np.nan,
                 差大於1e_8人數=RC.mask_n(int((d > 1e-8).sum())), 差大於1e_6人數=RC.mask_n(int((d > 1e-6).sum())),
                 任一方缺失人數=RC.mask_n(int((~ok).sum())))
        if sgc and "B0_sd" in a:
            r["σ最大絕對差"] = float(np.nanmax(np.abs(m.B0_sd.values - m[sgc].values)))
        for mine_c, cands in (("M0_mC", ["m_c", "mC"]), ("M0_s", ["s"])):
            oc = pick(names, cands)
            if oc and mine_c in a:
                bb = pd.read_parquet(mf, columns=[idc, oc]).rename(columns={idc: "geno_id"})
                bb["geno_id"] = bb.geno_id.astype(str)
                mm = a[["geno_id", mine_c]].merge(bb, on="geno_id")
                dd = np.abs(mm[mine_c].values - mm[oc].values)
                r[f"{mine_c} vs {oc} 最大絕對差"] = float(np.nanmax(dd))
        if fdc:
            r["折別不一致人數"] = RC.mask_n(int((m.fold5.values != m[fdc].values).sum()))
        r["結果"] = "已比對"
        r["主引擎欄名"] = ";".join(names)
        rows.append(r)
    out = pd.DataFrame(rows)
    RC.write_csv(out, os.path.join(RC.out_dir("recal", False), "b0_vs_main_engine.csv"))
    pd.set_option("display.width", 250)
    print(out.drop(columns=[c for c in ("主引擎欄名", "本模組欄名") if c in out]).to_string())


if __name__ == "__main__":
    main()
