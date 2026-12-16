#!/usr/bin/env python3
"""檢核:(a) 遮蔽掃描(人數格 1–9、疑似個人層級的大表);completeness_check.csv(計畫的每個 性狀 × 分數 是否出現在各表)。"""
import os
import re
import glob

import numpy as np
import pandas as pd

import tf_common as T

COUNT_RE = re.compile(r"(^n$|^n_|_n$|\bN\b|cases|controls|count|persons|people|participants|individuals|determinable|"
                      r"人數|病例|對照|quartile_total|excluded_from_previous)", re.I)
NOT_COUNT_RE = re.compile(r"(boot|variant|snp|tests?\b|batch|fold|bin\b|decile|^df$|rows|site|position|replicate|traits|cells|"
                          r"subgroups|untestable|significant|scores?\b|famil|holm|q <|\(k\)|matched|in s\b|weight|proportion|"
                          r"rate|share|ratio|mean|sd\b|median|p\d|corr|item|value|step|note|reason|status)", re.I)
ID_RE = re.compile(r"(geno_?id|sample_?id|\biid\b|\bfid\b|person_?id|participant_?id|^id$)", re.I)
AGG_KEYS = re.compile(r"(facet|subgroup|data role|metric|bin|trait|pgs|score|variant|array|chip|面向|子群)", re.I)
MAX_ROWS = 50_000


def is_count_col(name, registered):
    if name in registered:
        return True
    return bool(COUNT_RE.search(name)) and not NOT_COUNT_RE.search(name)


def _small(v):
    if v is None:
        return False
    if isinstance(v, str):
        s = v.strip()
        if s == "" or s.startswith("<"):
            return False
        try:
            v = float(s)
        except ValueError:
            return False
    try:
        v = float(v)
    except (TypeError, ValueError):
        return False
    return np.isfinite(v) and 1 <= v < T.MIN_CELL


def _registered_by_file():
    out = {}
    for kind in ("tables", "figures"):
        for e in T.load_registry(kind).values():
            f = e.get("file") or e.get("data")
            out[os.path.normpath(os.path.join(T.OUT, f))] = set(e.get("count_cols", []))
    return out


COLUMN_LOG = []


def _unit_reason(name, registered):
    if name in registered:
        return "person count", "registered as person-count column by the table function"
    if COUNT_RE.search(name) and not NOT_COUNT_RE.search(name):
        return "person count", "name rule (persons, N, cases, controls, counts of persons)"
    if COUNT_RE.search(name):
        return "not a person count", "name matched a count word but the unit is variants/tests/replicates/scores/etc."
    return "not a person count", "not a count column by name"


def scan_csv(path, registered, findings):
    rel = os.path.relpath(path, T.OUT)
    try:
        d = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False, low_memory=False)
    except pd.errors.EmptyDataError:
        return dict(file=rel, rows=0, count_columns_checked="(empty file)")
    cc = [c for c in d.columns if is_count_col(c, registered)]
    for c in d.columns:
        unit, why = _unit_reason(c, registered)
        n19 = int(d[c].map(_small).sum())
        if unit == "person count" or n19:
            COLUMN_LOG.append(dict(file=rel, column=c, treated_as=unit, reason=why, cells_with_values_1_to_9=n19))
    for c in cc:
        bad = d[c].map(_small)
        if bad.any():
            findings.append(dict(file=rel, sheet="", column=c, issue="person-count cell between 1 and 9", n_cells=int(bad.sum())))
    if len(d) > MAX_ROWS:
        idcol = [c for c in d.columns if ID_RE.search(c)]
        aggcol = [c for c in d.columns if AGG_KEYS.search(c)]
        if idcol or not aggcol:
            findings.append(dict(file=rel, sheet="", column=";".join(idcol), issue=f">{MAX_ROWS} rows and looks individual-level",
                                 n_cells=len(d)))
        else:
            findings.append(dict(file=rel, sheet="", column=";".join(aggcol[:4]),
                                 issue=f"info: >{MAX_ROWS} rows but aggregate (grouping keys present, no ID column)", n_cells=len(d)))
    return dict(file=rel, rows=len(d), count_columns_checked=";".join(cc))


def scan_xlsx(path, findings):
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True)
    reg = {}
    for e in T.load_registry("tables").values():
        reg[e["id"]] = set(e.get("count_cols", []))
    toc = {}
    ws = wb["Contents"]
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            continue
        toc[row[1]] = row[0]
    out = []
    for name in wb.sheetnames:
        ws = wb[name]
        header, nrow, bad = None, 0, {}
        registered = reg.get(toc.get(name), set())
        for row in ws.iter_rows(values_only=True):
            if header is None:
                header = [str(h) if h is not None else "" for h in row]
                cidx = [i for i, h in enumerate(header) if is_count_col(h, registered)] if name != "Contents" else []
                continue
            nrow += 1
            for i in cidx:
                if i < len(row) and _small(row[i]):
                    bad[header[i]] = bad.get(header[i], 0) + 1
        for c, k in bad.items():
            findings.append(dict(file=os.path.relpath(path, T.OUT), sheet=name, column=c, issue="person-count cell between 1 and 9", n_cells=k))
        if header and name != "Contents":
            for i in cidx:
                COLUMN_LOG.append(dict(file=os.path.relpath(path, T.OUT) + f"#{name}", column=header[i], treated_as="person count",
                                       reason=_unit_reason(header[i], registered)[1], cells_with_values_1_to_9=bad.get(header[i], 0)))
        if nrow > MAX_ROWS and header:
            idcol = [c for c in header if ID_RE.search(c)]
            aggcol = [c for c in header if AGG_KEYS.search(c)]
            if idcol or not aggcol:
                findings.append(dict(file=os.path.relpath(path, T.OUT), sheet=name, column=";".join(idcol),
                                     issue=f">{MAX_ROWS} rows and looks individual-level", n_cells=nrow))
        out.append(dict(file=os.path.relpath(path, T.OUT) + f"#{name}", rows=nrow))
    wb.close()
    return out


COMPLEMENT_TABLES = [("tableS6b_frozen_counts", ["Trait", "Data role"], ["Determinable N", "Cases", "Controls"]),
                     ("tableS7_accuracy_full", ["PGS ID", "Metric code"], ["N", "Cases", "Controls"]),
                     ("tableS8_calibration_full", ["PGS ID", "Metric code"], ["N", "Cases", "Controls"]),
                     ("tableS12b_generalization_subgroups", ["PGS ID", "Split", "Method", "Metric"], ["N"]),
                     ("tableS13_sensitivity_vs_main", ["PGS ID", "Variant", "Metric"], ["Variant N"]),
                     ("tableS5_missing_by_subgroup", ["PGS ID"], ["N"]),
                     ("tableS11b_recalibration_subgroups", ["PGS ID", "Method", "Metric"], ["N"])]


def complement_check():
    """跨表/表內互補查核:全體 − 其餘子群、十分位分箱 − 子群人數、表型清理各類 − 可連結人數。"""
    rows, summ = [], []
    for name, keys, cols in COMPLEMENT_TABLES:
        p = os.path.join(T.TAB, name + ".csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False, low_memory=False)
        if not set(keys) <= set(d.columns):
            continue
        f = T.complement_findings(d, keys, cols)
        summ.append(dict(check="overall minus other subgroups (same table)", table=name, groups_with_one_masked_cell=len(f),
                         derivable_1_to_9=sum(x["derivable"] for x in f)))
        rows += [dict(check="overall minus subgroups", table=name, **{k: v for k, v in x.items() if k not in ("index", "others")})
                 for x in f if x["derivable"]]
    # 十分位分箱:各箱 N 相加 = 子群 N(表 S8)
    p8, pb = os.path.join(T.TAB, "tableS8_calibration_full.csv"), os.path.join(T.TAB, "tableS8b_deciles.csv")
    if os.path.exists(p8) and os.path.exists(pb):
        s8 = pd.read_csv(p8, encoding="utf-8-sig", dtype=str, keep_default_na=False, usecols=["PGS ID", "Facet", "Subgroup", "N"])
        tot = s8.drop_duplicates(["PGS ID", "Facet", "Subgroup"]).set_index(["PGS ID", "Facet", "Subgroup"]).N.map(T._num)
        b = pd.read_csv(pb, encoding="utf-8-sig", dtype=str, keep_default_na=False, usecols=["PGS ID", "Facet", "Subgroup", "Bin", "N", "Cases"])
        n1 = nd = 0
        for col in ("N",):
            for k, g in b.groupby(["PGS ID", "Facet", "Subgroup"]):
                m = g[col].str.startswith("<")
                if m.sum() == 1 and k in tot.index and np.isfinite(tot[k]):
                    n1 += 1
                    imp = tot[k] - g.loc[~m, col].map(T._num).sum()
                    if 1 <= imp <= 9:
                        nd += 1
                        rows.append(dict(check="decile bins vs subgroup N (Table S8)", table="tableS8b_deciles", column=col,
                                         key=" | ".join(k), implied=imp, derivable=True))
        summ.append(dict(check="sum of decile-bin N versus subgroup N in Table S8", table="tableS8b_deciles",
                         groups_with_one_masked_cell=n1, derivable_1_to_9=nd))
    # 表型清理:各類人數 + 最終非缺失 = 可連結人數(145,949,樣本流程已公開)
    pa = os.path.join(T.TAB, "tableS6a_phenotype_definitions.csv")
    pf = os.path.join(T.TAB, "tableS20b_sample_flow.csv")
    if os.path.exists(pa) and os.path.exists(pf):
        a = pd.read_csv(pa, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        fl = pd.read_csv(pf, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        link = T._num(fl.iloc[0]["N"])
        cols = ["Raw missing (persons)", "Non-numeric set missing (persons)", "Out of plausible range set missing (persons)",
                "Unit mismatch set missing (persons)", "Final non-missing (persons)"]
        one = sums = 0
        for _, r in a.iterrows():
            m = [str(r.get(c, "")).startswith("<") for c in cols]
            if not any(m):
                continue
            known = sum(T._num(r[c]) for c, mm in zip(cols, m) if not mm and np.isfinite(T._num(r[c])))
            imp = link - known
            if sum(m) == 1:
                one += 1
                if 1 <= imp <= 9:
                    rows.append(dict(check="phenotype cleaning categories vs linkable N", table="tableS6a_phenotype_definitions",
                                     column=cols[m.index(True)], key=r.get("Trait code", ""), implied=imp, derivable=True))
            else:
                sums += 1
        summ.append(dict(check="phenotype cleaning categories + final non-missing = linkable N (145,949)", table="tableS6a_phenotype_definitions",
                         groups_with_one_masked_cell=one, derivable_1_to_9=sum(1 for r in rows if r["check"].startswith("phenotype")),
                         note=f"{sums} rows have 2–4 masked categories: only their SUM (<10 or slightly above) is implied, not any single cell"))
    pd.DataFrame(rows).to_csv(os.path.join(T.OUT, "mask_scan_complement.csv"), index=False, encoding="utf-8-sig")
    return pd.DataFrame(summ), pd.DataFrame(rows)


def write_scope(findings, scanned, comp_summary):
    cols = pd.read_csv(os.path.join(T.OUT, "mask_scan_columns.csv"), encoding="utf-8-sig") if os.path.exists(os.path.join(T.OUT, "mask_scan_columns.csv")) else pd.DataFrame()
    sc = pd.DataFrame(scanned)
    n_tab = int(sc.file.str.startswith("tables/").sum()) if len(sc) else 0
    n_fig = int(sc.file.str.startswith("figures/data/").sum()) if len(sc) else 0
    n_xl = int(sc.file.str.contains(r"\.xlsx#").sum()) if len(sc) else 0
    n_oth = len(sc) - n_tab - n_fig - n_xl
    ps = os.path.join(T.OUT, "mask_scan_secondary_suppression.csv")
    sup = pd.read_csv(ps, encoding="utf-8-sig").to_dict("records") if os.path.exists(ps) and os.path.getsize(ps) > 5 else []
    L = ["# 遮蔽掃描的範圍與規則(程式產生:checks.py)\n",
         f"- 產生時間:{T.now()}",
         f"- 掃描檔案:tables/*.csv {n_tab} 個;figures/data/*.csv {n_fig} 個;Results_tables.xlsx 工作表 {n_xl} 個(含目錄);"
         f"其他 CSV(completeness_check、read_log、key_numbers、spotcheck 等){n_oth} 個。逐檔列數見 `mask_scan_files.csv`。",
         "- 規則一(人數格):依欄位的統計單位判斷。人數欄 = 產表函式登記的人數欄(count_cols)+ 欄名規則(N、Cases、Controls、Persons、"
         "Count of persons、Determinable N 等),排除位點數、檢定數、重抽次數、性狀數、分數數等單位。人數欄中出現 1–9 的裸值即不通過。"
         "每個輸出檔被視為人數的欄,以及其他含 1–9 值但不視為人數的欄與理由,列在 `mask_scan_columns.csv`。",
         "- 規則二(個人層級):超過 50,000 列且有 ID 類欄位(geno_id、sample_id、IID 等)或沒有任何分組鍵的表即不通過;另檢查輸出資料夾內"
         "沒有 parquet、bed/bim/fam、pgen、npy/npz、pkl 等個人層級格式的檔。",
         "- 規則三(互補查核):見下表與 `mask_scan_complement.csv`。可由相減得出 1–9 的格,在產表時已做次級遮蔽(另遮蔽同面向中最小的已公開子群);"
         f"產表時加做的次級遮蔽 {len(sup)} 處(`mask_scan_secondary_suppression.csv`):" + "; ".join(
             f"{x['key']} {x['facet']} {x['column']}:保護 {x['protected']},加遮 {x['additionally_masked']}" for x in sup) + "。",
         "", "| 查核 | 表 | 恰有一格被遮蔽的組 | 可反推出 1–9 的組 | 說明 |", "|---|---|---|---|---|"]
    for r in comp_summary.itertuples():
        L.append(f"| {r.check} | {r.table} | {r.groups_with_one_masked_cell} | {r.derivable_1_to_9} | {getattr(r, 'note', '') if isinstance(getattr(r, 'note', ''), str) else ''} |")
    L += ["", f"- 人數欄共 {int((cols.treated_as == 'person count').sum()) if len(cols) else 0} 欄(跨所有輸出檔);"
          f"本次規則一、二的問題數:{int((~findings.issue.str.startswith('info')).sum())}。",
          "- 面向有缺失類別者(教育程度缺失 22 人、收案地區未歸組、晶片×收案期等)以 全體 − 其餘 得到的是「被遮蔽格 + 缺失者」的上界,不一定等於被遮蔽格;"
          "查核仍以 1–9 為準保守處理。",
          "", "## 未涵蓋的範圍", "",
          "- PNG/PDF 圖檔本身(只掃描其作圖資料 figures/data/*.csv;圖上沒有標示人數的文字,除圖 1 的樣本流程大數字)。",
          "- 05_最終交付/ 的 DOCX、PPTX、Markdown 稿件與其建置檔(不屬本工作包的輸出)。",
          "- 03_中間結果/ 的上游彙總檔(只讀,不在此掃描;其遮蔽由上游程式負責)。",
          "- README.md、key_numbers.md 等文字檔中的數字:key_numbers.csv 已納入規則一的掃描,但文字敘述未逐字檢查。"]
    with open(os.path.join(T.OUT, "mask_scan_scope.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def mask_scan():
    """掃描輸出資料夾內所有 CSV 與 xlsx。回傳 (findings DataFrame, 是否通過)。"""
    reg = _registered_by_file()
    findings, scanned = [], []
    for p in sorted(glob.glob(os.path.join(T.OUT, "**", "*.csv"), recursive=True)):
        if os.path.basename(p) in ("mask_scan.csv", "mask_scan_files.csv", "mask_scan_columns.csv", "mask_scan_complement.csv",
                                  "mask_scan_secondary_suppression.csv"):
            continue
        scanned.append(scan_csv(p, reg.get(os.path.normpath(p), set()), findings))
    for p in sorted(glob.glob(os.path.join(T.OUT, "**", "*.xlsx"), recursive=True)):
        scanned += scan_xlsx(p, findings)
    # 輸出資料夾內不應出現個人層級格式的檔
    for p in glob.glob(os.path.join(T.OUT, "**", "*"), recursive=True):
        if os.path.splitext(p)[1].lower() in (".parquet", ".bed", ".bim", ".fam", ".pgen", ".feather", ".pkl", ".npy", ".npz"):
            findings.append(dict(file=os.path.relpath(p, T.OUT), sheet="", column="", issue="individual-level file format in output", n_cells=0))
    f = pd.DataFrame(findings, columns=["file", "sheet", "column", "issue", "n_cells"])
    f.to_csv(os.path.join(T.OUT, "mask_scan.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(scanned).to_csv(os.path.join(T.OUT, "mask_scan_files.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(COLUMN_LOG).to_csv(os.path.join(T.OUT, "mask_scan_columns.csv"), index=False, encoding="utf-8-sig")
    COLUMN_LOG.clear()
    cs, cr = complement_check()
    write_scope(f, scanned, cs)
    if len(cr):
        f = pd.concat([f, pd.DataFrame([dict(file="(complement check)", sheet="", column="", issue="derivable small cell by subtraction",
                                             n_cells=len(cr))])], ignore_index=True)
        f.to_csv(os.path.join(T.OUT, "mask_scan.csv"), index=False, encoding="utf-8-sig")
    failed = f[~f.issue.str.startswith("info")]
    return f, failed.empty


# ---------------------------------------------------------------- 完整性
CHECK_TABLES = [("Table 3", "table3_overall_accuracy_calibration"), ("Table S7", "tableS7_accuracy_full"),
                ("Table S8", "tableS8_calibration_full"), ("Table S9", "tableS9_heterogeneity_tests"),
                ("Table S8b", "tableS8b_deciles"), ("Table S9b", "tableS9b_simultaneous_intervals"),
                ("Table S10", "tableS10_interaction_tests"), ("Table S11", "tableS11_recalibration_compare"),
                ("Table S12", "tableS12_generalization_compare"), ("Table S13", "tableS13_sensitivity_vs_main"),
                ("Table S14", "tableS14_dual_array"), ("Table S15", "tableS15_batch_icc"), ("Table S5", "tableS5_missing_by_subgroup")]


def _present(fname):
    p = os.path.join(T.TAB, fname + ".csv")
    if not os.path.exists(p):
        return None
    cols = pd.read_csv(p, nrows=0, encoding="utf-8-sig").columns
    if "PGS ID" not in cols:
        return set(), set()          # 整張表只有說明列(來源檔尚未產生)
    use = [c for c in cols if c in ("PGS ID", "Status", "Result status")]
    d = pd.read_csv(p, encoding="utf-8-sig", usecols=use, dtype=str, keep_default_na=False)
    st = d["Result status"] if "Result status" in d.columns else (d["Status"] if "Status" in d.columns else pd.Series("", index=d.index))
    ok = ~st.astype(str).str.startswith(T.NYP)
    return set(d.loc[ok, "PGS ID"]), set(d["PGS ID"])


def completeness():
    M = T.master()
    idx = T.analysis_index()
    pres = {tid: _present(f) for tid, f in CHECK_TABLES}
    s9c = None
    p9 = os.path.join(T.TAB, "tableS9c_random_four_group_diagnostic.csv")
    if os.path.exists(p9):
        x = pd.read_csv(p9, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        s9c = {k: "Present" for k in x["PGS ID"]} if "PGS ID" in x.columns else {}
    rows = []
    for _, r in M.iterrows():
        info = idx[(r.trait_key, r.pgs_id)]
        rec = {"Trait": r.trait_en, "Trait (Chinese)": r.trait_zh, "Trait code": r.trait_key, "PGS ID": r.pgs_id,
               "Source category": r.cat_label, "Main-analysis result files": info["status"] + (f" ({info['note']})" if info["note"] else ""),
               "Score file version (meta)": info["tag"] or ""}
        for tid, _ in CHECK_TABLES:
            pr = pres[tid]
            if pr is None:
                rec[tid] = "Table not generated"
            elif r.pgs_id in pr[0]:
                rec[tid] = "Present"
            elif r.pgs_id in pr[1]:
                rec[tid] = T.NYP
            elif not pr[1]:
                rec[tid] = T.NYP + " (whole table: source file not yet available)"
            else:
                rec[tid] = "Missing row (check)"
        rec["Table S9c (diagnostic, 9 scores by design)"] = s9c.get(r.pgs_id, "Not applicable (diagnostic run only for one score of each pilot and binary trait)") if s9c is not None else "Table not generated"
        rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(T.OUT, "completeness_check.csv"), index=False, encoding="utf-8-sig")
    # 32 個性狀都要出現在表 2b、表 3
    t3 = pd.read_csv(os.path.join(T.TAB, "table3_overall_accuracy_calibration.csv"), encoding="utf-8-sig")
    missing_traits = sorted(set(T.TRAIT_EN.values()) - set(t3.Trait))
    return d, missing_traits
