#!/usr/bin/env python3
"""遮蔽與資料保護掃描(驗證 4):掃描專案資料夾內 analysis/ 與 analysis_dev/ 的所有輸出檔。
  - 計數欄(n、cases、controls 及其他以 n_ 開頭但屬人數的欄)只能是 "<10"、空白或 ≥ 10 的整數;
  - 不得出現個人層級欄位(geno_id、Release_No 等),列數不得接近個人數;
  - 不得有 parquet/npz 等個人層級格式的檔。
結果印出並寫 SYNTH_scan_mask.csv。"""
import os
import sys
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

import an_lib as L

COUNT_COLS = {"n", "cases", "controls", "var_n", "main_n", "n_1", "n_2", "cases_1", "cases_2"}
FORBIDDEN_COLS = {"geno_id", "Release_No", "TWB1_ID", "TWB2_ID", "Sample_Name", "IID", "FID"}


def scan_file(p):
    issues = []
    if not p.endswith(".csv"):
        if p.endswith((".parquet", ".npz", ".pkl", ".feather")):
            issues.append("個人層級格式的檔不應放在專案資料夾")
        return issues, 0
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    bad_cols = FORBIDDEN_COLS & set(df.columns)
    if bad_cols:
        issues.append(f"含個人層級欄位 {sorted(bad_cols)}")
    if len(df) > 50000 and not {"facet", "subgroup", "metric"} <= set(df.columns):   # 長格式彙總表(面向×子群×指標)除外
        issues.append(f"列數 {len(df)} 過多,疑似個人層級")
    nbad = 0
    for c in df.columns:
        if c in COUNT_COLS:
            for v in df[c]:
                if v in ("", L.LT10):
                    continue
                try:
                    if int(float(v)) < L.C.MIN_CELL:
                        nbad += 1
                except ValueError:
                    pass
    if nbad:
        issues.append(f"{nbad} 個計數格 <10 未遮蔽")
    return issues, len(df)


def main():
    rows = []
    dirs = [L.OUT_DEV, L.OUT_REAL, os.path.join(L.C.MID, "interaction_94")] + \
        sorted(glob.glob(os.path.join(L.C.MID, "sensitivity"))) + sorted(glob.glob(os.path.join(L.C.MID, "sensitivity", "*")))
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for p in sorted(glob.glob(os.path.join(d, "*"))):
            if os.path.isdir(p):
                continue
            if os.path.basename(p).startswith("SYNTH_scan_mask"):
                continue
            iss, n = scan_file(p)
            rows.append(dict(file=os.path.relpath(p, L.C.MID), rows=n, issues="; ".join(iss), ok=not iss))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(L.OUT_DEV, "SYNTH_scan_mask.csv"), index=False)
    print(f"掃描 {len(df)} 個檔;有問題 {int((~df.ok).sum())} 個")
    if (~df.ok).any():
        print(df[~df.ok].to_string())
        sys.exit(1)


if __name__ == "__main__":
    main()
