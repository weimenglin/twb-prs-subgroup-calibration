#!/usr/bin/env python3
"""由實測 timing 檔估計全部分數的總時間。
用法:estimate_time.py <quant 性狀__分數> <binary 性狀__分數> [--engine-tag 後綴]
估計:每個數量分數 = recal + gen(height 實測);每個二元分數 = recal + gen(t2d 實測);
總 CPU 時間 = 60 × 數量 + 9 × 二元;牆鐘時間 ≈ 總 CPU 時間 / 有效平行度(行程池 W 個工作;
本機 6 實體核 / 12 執行緒,實測時同時有 4–13 個行程在跑,所以實測秒數已含競爭)。
同時以「最長單一工作」為下界(LPT 排程)。輸出 03_中間結果/recal_dev/SYNTH_time_estimate.csv。"""
import os
import sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import rc_common as RC  # noqa: E402

OD = RC.out_dir("recal", True)


def total(kind, key):
    f = os.path.join(OD if kind == "recal" else RC.out_dir("gen", True), f"SYNTH_{kind}_timing__{key}.csv")
    t = pd.read_csv(f)
    return t, float(t.loc[t["階段"] == "總計", "秒"].iloc[0])


def main():
    q, b = sys.argv[1], sys.argv[2]
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    rows = []
    tq_r, sq_r = total("recal", q + tag)
    tq_g, sq_g = total("gen", q + tag)
    tb_r, sb_r = total("recal", b)
    tb_g, sb_g = total("gen", b)
    nq, nb = 60, 9
    cpu = nq * (sq_r + sq_g) + nb * (sb_r + sb_g)
    longest = max(sq_r, sq_g, sb_r, sb_g)
    for W, eff in ((6, 6), (10, 7.5), (12, 8)):
        jobs = [sq_r] * nq + [sq_g] * nq + [sb_r] * nb + [sb_g] * nb
        jobs.sort(reverse=True)
        load = [0.0] * W
        for j in jobs:                       # LPT 排程(假設每個工作在競爭下的秒數與實測相同)
            i = load.index(min(load))
            load[i] += j
        rows.append(dict(工作行程數=W, 假設="每個工作的秒數 = 實測(實測時本機已有 4–13 個行程競爭)",
                         數量分數每個_recal秒=sq_r, 數量分數每個_gen秒=sq_g, 二元分數每個_recal秒=sb_r, 二元分數每個_gen秒=sb_g,
                         總CPU時=cpu / 3600, 估計牆鐘時_LPT=max(load) / 3600,
                         估計牆鐘時_以有效平行度=cpu / eff / 3600, 有效平行度=eff, 最長單一工作時=longest / 3600))
    df = pd.DataFrame(rows)
    RC.write_csv(df, os.path.join(OD, f"SYNTH_time_estimate{tag}.csv"))
    pd.set_option("display.width", 250)
    print(df.round(2).to_string())
    for nm, t in (("數量 recal", tq_r), ("數量 gen", tq_g), ("二元 recal", tb_r), ("二元 gen", tb_g)):
        print(nm, dict(zip(t["階段"], t["秒"])))


if __name__ == "__main__":
    main()
