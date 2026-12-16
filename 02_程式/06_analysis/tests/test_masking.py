#!/usr/bin/env python3
"""遮蔽規則的單元檢查(人造的彙總計數,不讀任何資料)。"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

import an_lib as L
import report as RP


def fake(tt, facets):
    """facets: list of (name, [(level, n, cases)], missing_n)。第一個必須是全體。"""
    groups, slices, g = [], [], 0
    for name, lv, miss in facets:
        for (lev, n, ca) in lv:
            d = dict(facet=name, level=lev, n=n, facet_missing_n=miss)
            if tt == "binary":
                d.update(cases=ca, controls=n - ca)
            groups.append(d)
        slices.append((name, g, g + len(lv)))
        g += len(lv)
    return types.SimpleNamespace(groups=groups, facet_slices=slices, tt=tt)


def main():
    res = []
    # (a) 一個子群病例 <10、該面向無缺失 → 需再遮蔽一個子群的病例(否則可由總和相減還原)
    e = fake("binary", [("全體", [("全體", 1000, 300)], 0), ("F", [("a", 400, 5), ("b", 300, 100), ("c", 300, 195)], 0)])
    c = RP.count_columns(e)
    hidden = [x["cases"] == L.LT10 for x in c[1:]]
    res.append(("單一子群病例 <10 → 另遮蔽一格", sum(hidden) >= 2 and hidden[0]))
    # (b) 對照 <10 → 病例也遮蔽,且差分保護
    e = fake("binary", [("全體", [("全體", 1000, 600)], 0), ("F", [("a", 200, 195), ("b", 800, 405)], 0)])
    c = RP.count_columns(e)
    res.append(("對照 <10 → 病例與對照同時遮蔽,另一子群也遮蔽", c[1]["cases"] == L.LT10 and c[1]["controls"] == L.LT10
                and c[2]["cases"] == L.LT10))
    # (c) 有缺失者(≥10)時,單一子群遮蔽即可
    e = fake("binary", [("全體", [("全體", 1000, 300)], 0), ("F", [("a", 380, 5), ("b", 300, 100), ("c", 300, 180)], 20)])
    c = RP.count_columns(e)
    res.append(("該面向有 ≥10 人缺失時不必再遮蔽", c[1]["cases"] == L.LT10 and c[2]["cases"] == 100))
    # (d) 凍結表為 <10 的格也遮蔽
    e = fake("quant", [("全體", [("全體", 5000, 0)], 0), ("F", [("a", 2500, 0), ("b", 2500, 0)], 0)])
    c = RP.count_columns(e, frozen={("F", "a"): {"n": L.LT10}})
    res.append(("凍結表 <10 → 同格遮蔽並做差分保護", c[1]["n"] == L.LT10 and c[2]["n"] == L.LT10))
    # (e) 掃描能抓到未遮蔽的格
    res.append(("掃描抓到 n = 5", RP.scan_mask(pd.DataFrame({"n": [5, 20, "<10"]})) == 1))
    res.append(("掃描不誤報", RP.scan_mask(pd.DataFrame({"n": [10, 20, "<10", ""], "cases": ["<10", 11, 12, 13]})) == 0))
    df = pd.DataFrame(res, columns=["check", "passed"])
    df.to_csv(os.path.join(L.OUT_DEV, "SYNTH_test_masking.csv"), index=False)
    print(df.to_string())
    assert df.passed.all()


if __name__ == "__main__":
    main()
