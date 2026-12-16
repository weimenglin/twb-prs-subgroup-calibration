#!/usr/bin/env python3
"""9.1 最後一段的隨機四組診斷(可選;本檔只提供批次指令,由 lead 在主分析跑完後啟動)。

對象:先導三個性狀(身高、BMI、LDL-C)與全部二元性狀,每個性狀一個分數(代表分數;無獨立分數者用 TPMI)。
每個工作 = run_main.py --diag-random4 200 --nboot 1000 --tag _diag4(主分析的表另存一份帶 _diag4 標記的檔,
不覆寫正式結果);跑完後執行 aggregate_inference.py --tag _diag4 產生 inference_diag4_diag_random4_summary.csv。
資源:數量性狀每次重抽約多 3.7 秒、峰值約 0.8 GB;二元性狀約 20 秒/次、峰值約 1.2 GB(合成資料實測)。
用法:run_diag_batch.py [--max-procs 2] [--partitions 200] [--nboot 1000] [--dry-run]
"""
import os
import sys
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_lib as L  # noqa: E402
from aggregate_inference import representative  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def jobs(partitions, nboot):
    sel = L.selected_scores()
    pick = dict(representative(sel))
    for _, r in sel[sel.category == "a"].iterrows():
        pick.setdefault(r.trait_key, r.pgs_id)
    traits = ["height", "bmi", "ldl"] + L.BINARY_TRAITS
    out = []
    for t in traits:
        if t in pick:
            out.append((f"{t}__{pick[t]}", [L.C.PYTHON, os.path.join(HERE, "run_main.py"), "--trait", t, "--score", pick[t],
                                           "--nboot", str(nboot), "--diag-random4", str(partitions), "--tag", "_diag4"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-procs", type=int, default=2)
    ap.add_argument("--partitions", type=int, default=200)
    ap.add_argument("--nboot", type=int, default=L.C.N_BOOT)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    js = jobs(a.partitions, a.nboot)
    for name, cmd in js:
        print(name, " ".join(cmd[1:]))
    if a.dry_run:
        return
    logd = os.path.join(L.C.DERIVED, "analysis", "logs")
    os.makedirs(logd, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(j):
        with open(os.path.join(logd, f"diag4__{j[0]}.log"), "w") as lf:
            return j[0], subprocess.call(j[1], stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=HERE)
    fails = []
    with ThreadPoolExecutor(a.max_procs) as ex:
        for name, rc in ex.map(run, js):
            print(f"[diag4] {name} rc={rc}", flush=True)
            if rc != 0:
                fails.append(name)
    rc = subprocess.call([L.C.PYTHON, os.path.join(HERE, "aggregate_inference.py"), "--tag", "_diag4"], cwd=HERE)
    if rc != 0:
        fails.append("aggregate_inference --tag _diag4")
    print(f"[diag4] 完成;失敗 {len(fails)}:{', '.join(fails)}", flush=True)
    if fails:
        sys.exit(1)   # 有失敗的工作時以非零碼結束,讓 run_all.sh 停下


if __name__ == "__main__":
    main()
