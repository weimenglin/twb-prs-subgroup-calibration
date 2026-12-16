#!/usr/bin/env python3
"""一鍵合成測試:~/twb_work/venv/bin/python 02_程式/05_scoring/tests/run_tests.py

1. make_synth 產生假資料(zip 內的 bed 等)到 ~/twb_work/derived/prs_calib/_synthetic_test/。
2. 以 run_scoring.main(與真實資料相同的程式路徑;只改路徑)跑 prepare → stream(兩晶片)→ post,
   用三組不同的區塊大小/讀取列數/執行緒數各跑一次。
3. 以 independent.full_reference(純 Python 逐位點逐人)重算全部分數 × 位點集合 × 補值版本與加權缺失比例,
   與引擎輸出逐人比對(容許差 1e-9 × (1 + |值|));比對計數(match_report)也逐項比對;
   檢核位點的獨立比對須全部一致;雙晶片者一致率須等於直接計算的值。
任何一項不符即以非零結束碼結束。結果摘要寫到 tests/last_test_result.txt。
"""
import os
import shutil
import sys
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import independent  # noqa: E402
import make_synth  # noqa: E402
import run_scoring  # noqa: E402
from sc_paths import IMP_SPLITS, SETS, Ctx  # noqa: E402
import config  # noqa: E402

ROOT = os.path.join(config.DERIVED, "_synthetic_test")
TOL = 1e-9
fails = []
lines = []


def say(msg):
    print(msg, flush=True)
    lines.append(msg)


def check(cond, msg):
    if not cond:
        fails.append(msg)
        say("  FAIL " + msg)


def masks_independent(ab_path, chips):
    ab = pd.read_parquet(ab_path)
    out = {}
    for c, spec in chips.items():
        fam = independent.read_fam(spec["prefix"])
        pos = {iid: j for j, iid in enumerate(fam)}
        m = {"all": set(range(len(fam)))}
        sets = {k: set() for k in IMP_SPLITS}
        for _, r in ab.iterrows():
            if r["chip"] != c or r["geno_id"] not in pos or not bool(r["in_analysis_pop"]):
                continue
            j = pos[r["geno_id"]]
            if r["split_time"] == "train":
                sets["time"].add(j)
            if r["split_twb2"] == "train":
                sets["twb2only"].add(j)
            for code, rg in (("N", "北"), ("C", "中"), ("S", "南"), ("E", "東")):
                if isinstance(r["split_region"], str) and r["split_region"] != rg:
                    sets[f"loo_{code}"].add(j)
        for k, v in sets.items():
            m[k] = v if v else None
        out[c] = m
    return out


def one_run(syn, label, block, read_rows, threads):
    work = os.path.join(ROOT, f"run_{label}")
    if os.path.exists(work):
        shutil.rmtree(work)
    ctx = Ctx(chips=syn["chips"], score_dir=syn["score_dir"], selected=syn["selected"],
              analysis_base=syn["analysis_base"], lab_info=syn["lab_info"],
              score_check=os.path.join(work, "none.csv"), out_mid=os.path.join(work, "mid"),
              der=os.path.join(work, "der"), logdir=os.path.join(work, "logs"), is_test=True,
              block=block, read_rows=read_rows, threads=threads)
    run_scoring.main(["--scores", "all", "--chip", "both", "--tag", "test"], ctx=ctx)
    return ctx, work


def compare(syn, ctx, ref, counts, label):
    od = os.path.join(ctx.out_mid, "test")
    ncmp = 0
    for c in ("TWB1", "TWB2"):
        eng = pd.read_parquet(os.path.join(ctx.der_scores, f"scores_{c}_test.parquet"))
        for pgs in ("PGS900001", "PGS900002", "PGS900004", "PGS900005"):
            for s in SETS:
                imps = ["all"] + (list(IMP_SPLITS) if s == "S" else [])
                for imp in imps:
                    r = ref.get((c, pgs, s, imp), "MISSING")
                    col = f"{pgs}__{s}__{imp}"
                    check(col in eng.columns, f"[{label}] 缺欄 {c} {col}")
                    if col not in eng.columns:
                        continue
                    e = eng[col].to_numpy()
                    if r is None:
                        check(np.isnan(e).all(), f"[{label}] {c} {col} 應為 NaN(無法計分/不適用)")
                    elif r == "MISSING":
                        check(False, f"[{label}] 參考值缺 {c} {col}")
                    else:
                        r = np.asarray(r)
                        ok = np.abs(e - r) <= TOL * (1 + np.abs(r))
                        check(ok.all(), f"[{label}] {c} {col} 不一致:最大差 {np.nanmax(np.abs(e - r)):.3e}")
                    ncmp += 1
            col = f"{pgs}__S__wmiss"
            r = ref.get((c, pgs, "S", "wmiss"))
            e = eng[col].to_numpy()
            if r is None:
                check(np.isnan(e).all(), f"[{label}] {c} {col} 應為 NaN")
            else:
                check(np.allclose(e, r, rtol=0, atol=1e-12), f"[{label}] {c} {col} 加權缺失不一致")
            ncmp += 1
    say(f"  [{label}] 分數欄比對 {ncmp} 組(每組逐人)")
    # match_report 計數
    rep = pd.read_csv(os.path.join(od, "match_report.csv"))
    for c in ("TWB1", "TWB2"):
        for pgs in ("PGS900001", "PGS900002", "PGS900004", "PGS900005"):
            rr = rep[(rep.pgs_id == pgs) & (rep.chip == c)].iloc[0]
            cnt = counts[(c, pgs)]
            for s in SETS:
                check(int(rr[f"n_{s}"]) == cnt[f"n_{s}"], f"[{label}] {c} {pgs} n_{s} {rr[f'n_{s}']} ≠ {cnt[f'n_{s}']}")
            check(int(rr["n_matched"]) == cnt["n_matched"], f"[{label}] {c} {pgs} n_matched")
            check(int(rr["n_flip_matched"]) == cnt["n_flip"], f"[{label}] {c} {pgs} n_flip")
            for k in ("pos_absent", "allele_mismatch", "dup_multi", "weight_na", "no_hm", "nonauto", "no_oa",
                      "oa_inf_pos_absent", "oa_inf_ea_not_in_bim", "oa_inf_multi", "oa_inf_disagree"):
                check(int(rr[f"excl_{k}"]) == cnt[k], f"[{label}] {c} {pgs} excl_{k} {rr[f'excl_{k}']} ≠ {cnt[k]}")
            check(int(rr["n_oa_inferred_both_chips"]) == cnt["n_inferred"], f"[{label}] {c} {pgs} n_oa_inferred")
            check(int(rr["n_oa_inferred_this_chip_only"]) == cnt["n_chiponly"], f"[{label}] {c} {pgs} n_chiponly")
    st = rep[rep.pgs_id == "PGS900003"]["status"].unique().tolist()
    check(st == ["編碼不支援,未分析"], f"[{label}] 非加性分數狀態 {st}")
    st = rep[rep.pgs_id == "PGS900004"]["status"].unique().tolist()
    check(st == ["無法計分(S 為空)"], f"[{label}] S 為空分數狀態 {st}")
    # 檢核位點
    for c in ("TWB1", "TWB2"):
        cr = pd.read_csv(os.path.join(od, f"check_result_{c}.csv"))
        check(len(cr) > 0 and int(cr["n_disagree"].fillna(0).sum()) == 0, f"[{label}] {c} 檢核位點有不一致")
        check("note" not in cr or not cr["note"].astype(str).str.contains("不相符").any(), f"[{label}] {c} 檢核位點判定不相符")
    chk = pd.read_csv(os.path.join(od, "check_variants.csv"))
    say(f"  [{label}] 檢核位點 {len(chk)} 個,類別 {sorted(chk.category.unique())}")
    # 雙晶片一致率:直接以獨立解碼計算
    dc = pd.read_csv(os.path.join(od, "dual_chip_concordance.csv"))
    dv = pd.read_parquet(os.path.join(ctx.der_match, "test", "dual_variants.parquet"))
    d = {}
    for c in ("TWB1", "TWB2"):
        sp = syn["chips"][c]
        bim, _ = independent.read_bim_info(sp["prefix"])
        rows = independent.read_bed_rows(sp["zip"], sp["member"], syn["N"][c], len(bim))
        d[c] = (bim, rows)
    same = diff = anym = 0
    for _, v in dv.iterrows():
        for a, b in syn["dual"]:
            x1 = independent.decode_row(d["TWB1"][1][int(v.row_TWB1)], syn["N"]["TWB1"])[a]
            x2 = independent.decode_row(d["TWB2"][1][int(v.row_TWB2)], syn["N"]["TWB2"])[b]
            if x1 is None or x2 is None:
                anym += 1
                continue
            e1 = x1 if v.effA1_TWB1 else 2 - x1
            e2 = x2 if v.effA1_TWB2 else 2 - x2
            same += e1 == e2
            diff += e1 != e2
    g = dict(zip(dc["項目"], dc["值"]))
    check(int(g["一致的基因型對數(兩邊皆非缺失且相同)"]) == same, f"[{label}] 雙晶片一致數")
    check(int(g["不一致的基因型對數"]) == diff, f"[{label}] 雙晶片不一致數")
    check(int(g["任一邊缺失的對數"]) == anym, f"[{label}] 雙晶片任一缺失數")
    say(f"  [{label}] 雙晶片:一致 {same}、不一致 {diff}、任一缺失 {anym}")
    # 專案資料夾 / 彙總目錄不得有長度 = 樣本數的檔
    for f in os.listdir(od):
        check(not f.endswith(".parquet"), f"[{label}] 彙總目錄出現 parquet {f}")


def main():
    if os.path.exists(ROOT):
        shutil.rmtree(ROOT)
    syn = make_synth.make(os.path.join(ROOT, "data"))
    say("合成資料已產生")
    masks = masks_independent(syn["analysis_base"], syn["chips"])
    ref, counts = independent.full_reference(
        {k: v for k, v in syn["scores"].items()}, syn["chips"], masks)
    check(counts.get("PGS900003") == "nonadditive", "獨立寫法未判出非加性")
    # 合成資料應真的涵蓋各情形
    rep_cov = {k: v for k, v in counts.items() if isinstance(k, tuple) and k[1] == "PGS900001"}
    for c in ("TWB1", "TWB2"):
        cc = rep_cov[(c, "PGS900001")]
        say(f"  覆蓋({c}):{cc}")
        for k in ("n_flip", "pos_absent", "allele_mismatch", "dup_multi", "no_oa", "nonauto", "no_hm", "weight_na"):
            check(cc[k] > 0, f"合成資料未涵蓋 {k}({c})")
    for c in ("TWB1", "TWB2"):
        cc = counts[(c, "PGS900005")]
        say(f"  覆蓋 PGS900005({c}):{cc}")
        for k in ("n_inferred", "n_chiponly", "oa_inf_pos_absent", "oa_inf_ea_not_in_bim", "oa_inf_multi",
                  "oa_inf_disagree", "n_S", "n_S_amb", "n_S_chipmax"):
            check(cc[k] > 0, f"合成資料未涵蓋 {k}(PGS900005,{c})")
    for label, block, rr, th in (("K3_R2_T1", 3, 2, 1), ("K7_R5_T3", 7, 5, 3), ("K512_R64_T8", 512, 64, 8)):
        try:
            ctx, work = one_run(syn, label, block, rr, th)
            compare(syn, ctx, ref, counts, label)
        except Exception:  # noqa: BLE001
            fails.append(f"[{label}] 例外:{traceback.format_exc()}")
            say(traceback.format_exc())
    say("=" * 60)
    say("全部通過" if not fails else f"失敗 {len(fails)} 項")
    for f in fails:
        say("  " + f.splitlines()[0])
    with open(os.path.join(HERE, "last_test_result.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
