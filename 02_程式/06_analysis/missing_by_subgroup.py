#!/usr/bin/env python3
"""6.4 表 S5:位點集合 S 內,個人缺失基因型比例(以 |權重| 加權;分數欄 {pgs}__S__wmiss)依子群的分布。

分析母群內,每個分數 × 面向(全體、主要 4 個、次要 7 個)× 子群:人數、平均、P5、P25、P50、P75、P95。
人數 < 10 的子群整列遮蔽。輸出 03_中間結果/analysis/table_S5_missing_by_subgroup.csv。
用法:missing_by_subgroup.py [--scores PGS...](預設:prs_selected 中分數檔已有 wmiss 欄者)
"""
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import an_lib as L  # noqa: E402

Q = [5, 25, 50, 75, 95]


def table(score, base):
    s = L.load_score(score, variant_set="S", impute="wmiss")
    src = dict(L.LAST_SCORE_SOURCE)
    v = s.reindex(base.geno_id.values).values.astype(float)
    rows = []
    for name, col, levels, cls in L.FACETS:
        lab = np.full(len(base), "全體", dtype=object) if col is None else \
            base[col].astype(object).where(base[col].notna(), "").astype(str).values
        for lv in levels:
            x = v[(lab == lv) & np.isfinite(v)]
            n = len(x)
            r = dict(score=score, score_tag=src.get("tag"), facet=name, facet_class=cls, subgroup=lv)
            if n < L.C.MIN_CELL:
                r.update(n=L.LT10)
            else:
                r.update(n=n, mean=x.mean(), **{f"P{q}": np.percentile(x, q) for q in Q})
            rows.append(r)
    return rows, int((~np.isfinite(v)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="")
    a = ap.parse_args()
    sel = L.selected_scores()
    scores = a.scores.split(",") if a.scores else list(sel.pgs_id)
    base = L.read_base()
    rows, miss = [], {}
    for sc in scores:
        try:
            r, nm = table(sc, base)
        except FileNotFoundError:
            continue
        rows += r
        miss[sc] = nm
    df = pd.DataFrame(rows).merge(sel[["pgs_id", "trait", "category"]].rename(columns={"pgs_id": "score"}), on="score", how="left")
    p = os.path.join(L.OUT_REAL, "table_S5_missing_by_subgroup.csv")
    os.makedirs(L.OUT_REAL, exist_ok=True)
    df.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")
    print(f"{df.score.nunique()} 個分數,{len(df)} 列;分析母群中 wmiss 缺值人數:{miss}")


if __name__ == "__main__":
    main()
