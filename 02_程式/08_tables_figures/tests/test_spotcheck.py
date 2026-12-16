#!/usr/bin/env python3
"""隨機抽 30 個表中的數字回查來源檔(獨立寫法:直接以 pandas 讀來源檔,不經過產表程式的轉換函式)。

用法:~/twb_work/venv/bin/python tests/test_spotcheck.py [--seed N] [--n 30]
結果寫到 04_表圖/spotcheck_result.csv;全部一致時結束碼 0,否則 1。
抽樣方式:先在每類可回查的格子(表 1、2a、2b、3、4a、S4、S6b、S7、S8、S8b、S9、S9b、S11、S12、S14、S16、S20)中各自建立
候選清單,再以固定種子平均分配抽出共 n 個(每類至少 1 個,剩下的依序輪流)。只抽「有值」的格子(不抽 Not yet produced)。
"""
import os
import re
import sys
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import config as C  # noqa: E402

OUT = os.environ.get("TF_OUT", os.path.join(C.PROJECT, "04_表圖"))
TAB = os.path.join(OUT, "tables")
MID = C.MID
AN = os.path.join(MID, "analysis")
NUM = re.compile(r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.I)


def rt(name):
    return pd.read_csv(os.path.join(TAB, name + ".csv"), encoding="utf-8-sig", low_memory=False)


def decimals(s):
    s = str(s)
    if "e" in s.lower():
        mant, ex = s.lower().split("e")
        d = len(mant.split(".")[1]) if "." in mant else 0
        return d - int(ex)
    return len(s.split(".")[1]) if "." in s else 0


def close(out_str, src_val):
    """輸出(可能經四捨五入的字串)與來源值是否一致:差 <= 0.5 × 10^-(小數位數) + 極小誤差。"""
    try:
        o = float(out_str)
        s = float(src_val)
    except (TypeError, ValueError):
        return str(out_str).strip() == str(src_val).strip()
    if np.isnan(o) and np.isnan(s):
        return True
    tol = 0.5 * 10 ** (-decimals(out_str)) + 1e-9 * max(1, abs(s))
    return abs(o - s) <= tol


def est_file(trait, pgs):
    return pd.read_csv(os.path.join(AN, f"{trait}__{pgs}__estimates.csv"))


def trait_key_map():
    sel = pd.read_csv(C.SELECTED)
    sel = sel[sel.in_study == "yes"]
    sys.path.insert(0, os.path.join(C.CODE, "04_phenotype"))
    from p0_lib import TRAIT_PRS_NAME
    inv = {v: k for k, v in TRAIT_PRS_NAME.items()}
    return dict(zip(sel.pgs_id, sel.trait.map(inv)))


FAC = {"Overall": "全體", "Sex": "性別", "Age group": "年齡層", "Education": "教育程度", "PC1 quartile": "PC1 四分位",
       "Genotyping array": "晶片", "Recruitment period": "收案期", "Array x period": "晶片×收案期", "Parental origin": "父母籍貫",
       "Recruitment region": "收案地區", "Genetic-distance quartile": "遺傳距離四分位", "Sex x age group": "性別×年齡層"}
SUB = {"All": "全體", "Male": "男", "Female": "女", "Junior high or less": "國中以下", "Senior high/vocational": "高中職",
       "College/university": "大學專科", "Graduate school": "研究所以上", "Both parents Hoklo": "皆閩南", "Both parents Hakka": "皆客家",
       "Both parents Mainlander": "皆大陸各省", "Other/mixed": "其他組合", "North": "北", "Central": "中", "South": "南", "East": "東"}


def sub_zh(s):
    if s in SUB:
        return SUB[s]
    for en, zh in SUB.items():
        if s.startswith(en + " "):
            return zh + s[len(en):]
    return s


def candidates():
    """回傳 {類別: [ (描述, 輸出字串, 取來源值的函式) ]}。"""
    K = trait_key_map()
    C_ = {}
    # 表 3:格式化的 "est (lo, hi)"
    t3 = rt("table3_overall_accuracy_calibration")
    m3 = {"Incremental R2 (E1)": "inc_r2", "PRS_z coefficient per SD (trait units)": "beta_prs", "90% PI coverage (E2)": "cov90",
          "Mean bias (observed - predicted)": "mean_bias", "AUC (E3)": "auc", "OR per SD": "or_per_sd",
          "Liability R2 (scenario ii)": "r2_l_kall", "O/E (E4)": "oe", "Calibration slope (E4)": "cal_slope",
          "PRS calibration slope": "prs_cal_slope"}
    L = []
    for _, r in t3.iterrows():
        for col, m in m3.items():
            v = str(r[col])
            nums = NUM.findall(v)
            if len(nums) != 3:
                continue
            for k, part in enumerate(["estimate", "ci_lo", "ci_hi"]):
                def src(t=K[r["PGS ID"]], p=r["PGS ID"], m=m, part=part):
                    e = est_file(t, p)
                    return e[(e.facet == "全體") & (e.metric == m)][part].iloc[0]
                L.append((f"Table 3 {r['PGS ID']} {col} [{part}]", nums[k], src))
    C_["Table 3"] = L
    # 表 1:比對率
    t1 = rt("table1_traits_and_prs")
    L = []
    for _, r in t1.iterrows():
        for ch in ("TWB1", "TWB2"):
            for col, sc in ((f"{ch}: |weight|-weighted proportion in S", "wprop_S"), (f"{ch}: variants in scoring set S, n", "n_S")):
                def src(p=r["PGS ID"], ch=ch, sc=sc):
                    m = pd.read_csv(os.path.join(MID, "scoring", "all", "match_report.csv"))
                    return m[(m.pgs_id == p) & (m.chip == ch)][sc].iloc[0]
                L.append((f"Table 1 {r['PGS ID']} {col}", str(r[col]), src))
    C_["Table 1"] = L
    # 表 2a、2b
    t2 = rt("table2a_population")
    L = []
    for _, r in t2.iterrows():
        def src(f=r.Facet, s=r.Subgroup):
            d = pd.read_csv(os.path.join(MID, "step0_frozen", "table2_descriptives.csv"))
            return d[(d["面向"] == FAC[f]) & (d["子群"] == sub_zh(s))]["人數"].iloc[0]
        L.append((f"Table 2a N {r.Facet}/{r.Subgroup}", str(r.N), src))
        nums = NUM.findall(str(r["Age, mean (SD)"]))
        def src2(f=r.Facet, s=r.Subgroup):
            d = pd.read_csv(os.path.join(MID, "step0_frozen", "table2_descriptives.csv"))
            return d[(d["面向"] == FAC[f]) & (d["子群"] == sub_zh(s))]["年齡平均"].iloc[0]
        L.append((f"Table 2a age mean {r.Facet}/{r.Subgroup}", nums[0], src2))
    C_["Table 2a"] = L
    t2b = rt("table2b_traits")
    L = []
    for _, r in t2b.iterrows():
        def src(t=r["Trait (Chinese)"]):
            d = pd.read_csv(os.path.join(MID, "step0_frozen", "frozen_counts.csv"), usecols=["性狀", "面向", "資料角色", "可判定人數"])
            return d[(d["性狀"] == t) & (d["面向"] == "全體") & (d["資料角色"] == "all")]["可判定人數"].iloc[0]
        L.append((f"Table 2b determinable N {r['Trait (Chinese)']}", str(r["Determinable N (analysis population)"]), src))
    C_["Table 2b"] = L
    # 表 4a(族別合計)
    t4 = rt("table4a_family_tests")
    fs = pd.read_csv(os.path.join(AN, "inference_family_summary.csv"))
    fam = {"A: accuracy, independent scores (confirmatory)": "A_獨立", "B: calibration, independent scores (confirmatory)": "B_獨立",
           "A-TPMI: accuracy, TPMI scores (non-confirmatory)": "A_TPMI", "B-TPMI: calibration, TPMI scores (non-confirmatory)": "B_TPMI",
           "C: secondary facets / secondary metrics (descriptive)": "C_描述性", "Not in a family (unadjusted p only)": "未列入族"}
    L = []
    for _, r in t4[t4["Endpoint metric"] == "All endpoints in family"].iterrows():
        for col, sc in (("Tests", "n_tests"), ("Holm-significant (family-wise 5%)", "n_holm_sig")):
            L.append((f"Table 4a {r.Family} {col}", str(r[col]), lambda f=fam[r.Family], sc=sc: fs[fs.family == f][sc].iloc[0]))
    C_["Table 4a"] = L
    # S7、S8(長表數值)
    for tname, label in (("tableS7_accuracy_full", "Table S7"), ("tableS8_calibration_full", "Table S8")):
        d = rt(tname)
        d = d[d["Estimate"].notna()]
        L = []
        for _, r in d.sample(min(400, len(d)), random_state=1).iterrows():
            for col, part in (("Estimate", "estimate"), ("95% CI lower", "ci_lo"), ("95% CI upper", "ci_hi")):
                def src(p=r["PGS ID"], f=r.Facet, s=r.Subgroup, m=r["Metric code"], part=part):
                    e = est_file(K[p], p)
                    return e[(e.facet == FAC[f]) & (e.subgroup == sub_zh(s)) & (e.metric == m)][part].iloc[0]
                L.append((f"{label} {r['PGS ID']} {r.Facet}/{r.Subgroup} {r['Metric code']} [{part}]", str(r[col]), src))
        C_[label] = L
    # S8b 十分位
    d = rt("tableS8b_deciles")
    d = d[d["Observed"].notna()]
    L = []
    for _, r in d.sample(min(200, len(d)), random_state=2).iterrows():
        def src(p=r["PGS ID"], f=r.Facet, s=r.Subgroup, b=r.Bin):
            x = pd.read_csv(os.path.join(AN, f"{K[p]}__{p}__deciles.csv"))
            return x[(x.facet == FAC[f]) & (x.subgroup == sub_zh(s)) & (x["bin"] == b)]["observed"].iloc[0]
        L.append((f"Table S8b {r['PGS ID']} {r.Facet}/{r.Subgroup} bin {r.Bin} observed", str(r.Observed), src))
    C_["Table S8b"] = L
    # S9 檢定
    d = rt("tableS9_heterogeneity_tests")
    d = d[d["p (unadjusted)"].notna()]
    ft = pd.read_csv(os.path.join(AN, "inference_family_tests.csv"))
    L = []
    for _, r in d.sample(min(200, len(d)), random_state=3).iterrows():
        for col, sc in (("p (unadjusted)", "p"), ("Wald T", "T"), ("p (Holm, within family)", "p_holm")):
            if pd.isna(r[col]):
                continue
            L.append((f"Table S9 {r['PGS ID']} {r.Facet} {r['Metric code']} {col}", str(r[col]),
                      lambda p=r["PGS ID"], f=r.Facet, m=r["Metric code"], sc=sc:
                      ft[(ft.score == p) & (ft.facet == FAC[f]) & (ft.metric == m)][sc].iloc[0]))
    C_["Table S9"] = L
    # S9b 同步區間
    d = rt("tableS9b_simultaneous_intervals")
    d = d[(d["Estimate"].notna()) & (d["Contrast set"] == "Subgroup values")]
    L = []
    for _, r in d.sample(min(200, len(d)), random_state=4).iterrows():
        def src(p=r["PGS ID"], f=r.Facet, m=r["Metric code"], c=r.Contrast):
            x = pd.read_csv(os.path.join(AN, f"{K[p]}__{p}__simultaneous.csv"))
            return x[(x.facet == FAC[f]) & (x.metric == m) & (x.group == "value") & (x.contrast == sub_zh(c))]["lo"].iloc[0]
        L.append((f"Table S9b {r['PGS ID']} {r.Facet} {r['Metric code']} {r.Contrast} lower", str(r["Simultaneous 95% CI lower"]), src))
    C_["Table S9b"] = L
    # S4
    d = rt("tableS4_match_rate")
    L = []
    for _, r in d.iterrows():
        L.append((f"Table S4 {r['PGS ID']} {r.Array} In S, |w|-weighted", str(r["In S, |w|-weighted"]),
                  lambda p=r["PGS ID"], ch=r.Array: (lambda m: m[(m.pgs_id == p) & (m.chip == ch)]["wprop_S"].iloc[0])(
                      pd.read_csv(os.path.join(MID, "scoring", "all", "match_report.csv")))))
    C_["Table S4"] = L
    # S6b
    d = rt("tableS6b_frozen_counts").sample(300, random_state=5)
    fc = pd.read_csv(os.path.join(MID, "step0_frozen", "frozen_counts.csv"), dtype=str)
    L = []
    for _, r in d.iterrows():
        def src(t=r["Trait (Chinese)"], f=r.Facet, s=r.Subgroup, role=r["Data role"]):
            role_zh = role
            for en, zh in (("North", "北"), ("Central", "中"), ("South", "南"), ("East", "東")):
                role_zh = role_zh.replace(en, zh)
            return fc[(fc["性狀"] == t) & (fc["面向"] == FAC[f]) & (fc["子群"] == sub_zh(s)) & (fc["資料角色"] == role_zh)]["可判定人數"].iloc[0]
        L.append((f"Table S6b {r['Trait (Chinese)']} {r.Facet}/{r.Subgroup} {r['Data role']} N", str(r["Determinable N"]), src))
    C_["Table S6b"] = L
    # S11、S12
    for tname, label, srcf, extra in (("tableS11_recalibration_compare", "Table S11", "recalibration/recal_compare_ALL.csv", None),
                                      ("tableS12_generalization_compare", "Table S12", "internal_generalization/gen_compare_ALL.csv", "Split")):
        d = rt(tname)
        d = d[d["Estimate"].notna()]
        s = pd.read_csv(os.path.join(MID, srcf))
        qmap = {"D (mean |deviation from ideal| over 14 primary subgroups)": "D", "Between-subgroup range": "全距",
                "Mean interval width (overall)": "平均區間寬度(全體)", "Mean interval score (overall)": "平均區間評分(全體)"}
        smap = {"Time (train 2008–2017, evaluate 2018–2021)": "time", "TWB2-only training (evaluate 2018–2021)": "twb2",
                "Leave-one-region-out: North": "region_北", "Leave-one-region-out: Central": "region_中",
                "Leave-one-region-out: South": "region_南", "Leave-one-region-out: East": "region_東"}
        L = []
        for _, r in d.sample(min(200, len(d)), random_state=6).iterrows():
            def src(r=r, s=s, extra=extra, qmap=qmap, smap=smap):
                x = s[(s["分數"] == r["PGS ID"]) & (s["量"] == qmap[r.Quantity]) & (s["比較"].str.replace("−", "-") == r.Comparison)]
                if extra:
                    x = x[x["切分"] == smap[r[extra]]]
                return x["估計值"].iloc[0]
            L.append((f"{label} {r['PGS ID']} {r.Quantity[:12]} {r.Comparison}" + (f" {r[extra]}" if extra else ""), str(r.Estimate), src))
        C_[label] = L
    # S14
    d = rt("tableS14_dual_array")
    s14 = pd.read_csv(os.path.join(MID, "dualchip", "score_summary.csv"))
    L = [(f"Table S14 {r['PGS ID']} corr", str(r["Pearson correlation"]),
          lambda p=r["PGS ID"]: s14[s14.pgs_id == p]["corr"].iloc[0]) for _, r in d[d["Pearson correlation"].notna()].iterrows()]
    C_["Table S14"] = L
    # S16
    d = rt("tableS16_power").sample(200, random_state=7)
    s16 = pd.read_csv(os.path.join(AN, "table_S16_power.csv"))
    L = []
    for i, r in d.iterrows():
        L.append((f"Table S16 row {i} mdd", str(r["Minimum detectable difference"]), lambda i=i: s16.loc[i, "mdd"]))
    C_["Table S16"] = L
    # S20
    d = rt("tableS20_retention")
    s20 = pd.read_csv(os.path.join(MID, "step0_frozen", "retention_by_subgroup.csv"))
    L = [(f"Table S20 {r.Facet}/{r.Subgroup} retention", str(r.Retention), lambda i=i: s20.loc[i, "保留率"]) for i, r in d.iterrows()]
    C_["Table S20"] = L
    return {k: v for k, v in C_.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    cand = candidates()
    cats = sorted(cand)
    picks = []
    order = list(rng.permutation(cats))
    k = 0
    while len(picks) < a.n:
        c = order[k % len(order)]
        pool = cand[c]
        j = int(rng.integers(len(pool)))
        if (c, j) not in [(p[0], p[1]) for p in picks]:
            picks.append((c, j))
        k += 1
    rows = []
    for c, j in picks:
        desc, out, f = cand[c][j]
        try:
            sv = f()
            ok = close(out, sv)
        except Exception as e:  # noqa: BLE001
            sv, ok = f"lookup error: {e!r}", False
        rows.append(dict(category=c, cell=desc, output_value=out, source_value=sv, match=ok))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "spotcheck_result.csv"), index=False, encoding="utf-8-sig")
    print(d[["category", "match"]].groupby("category").agg(n=("match", "size"), ok=("match", "sum")).to_string())
    bad = d[~d.match]
    print(f"抽查 {len(d)} 個數字(種子 {a.seed}):一致 {int(d.match.sum())},不一致 {len(bad)}")
    if len(bad):
        print(bad.to_string())
    return 0 if bad.empty else 1


if __name__ == "__main__":
    sys.exit(main())
