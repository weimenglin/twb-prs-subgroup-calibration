#!/usr/bin/env python3
"""第 10 節敏感度分析的批次執行(variants × 分數),行程池平行。

用法:run_sensitivity_batch.py [--variants v1,v2] [--only t1,t2] [--scores ...] [--max-procs 3] [--force]
  預設跑 variants.VARIANTS 中除 main 以外的全部變體;main(一致性檢查)只對每個性狀的代表分數跑。
  已有 meta.json 且分數檔 tag 與目前相同者跳過(--force 重跑)。不適用的組合由 run_variant 寫出狀態。
記錄:~/twb_work/derived/prs_calib/sensitivity/logs/
"""
import os
import sys
import json
import time
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_lib as L  # noqa: E402
import variants as V  # noqa: E402
from run_batch import done_with_current_tag  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--scores", default="")
    ap.add_argument("--max-procs", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    sel = L.selected_scores()
    if a.only:
        sel = sel[sel.trait_key.isin(a.only.split(","))]
    if a.scores:
        sel = sel[sel.pgs_id.isin(a.scores.split(","))]
    from aggregate_inference import representative
    rep = representative(L.selected_scores())
    vs = a.variants.split(",") if a.variants else [v for v in V.VARIANTS if v != "main"] + ["main"]
    logd = os.path.join(L.C.DERIVED, "sensitivity", "logs")
    os.makedirs(logd, exist_ok=True)
    jobs = []
    for v in vs:
        for _, r in sel.iterrows():
            if v == "main" and rep.get(r.trait_key, None) != r.pgs_id:
                continue
            ok, _ = V.applicable(v, r.trait_key, r.pgs_id)
            meta = os.path.join(L.C.MID, "sensitivity", v, f"{r.trait_key}__{r.pgs_id}__meta.json")
            if not a.force and ok and done_with_current_tag(meta, r.pgs_id, V.VARIANTS[v].get("variant_set", "S")):
                continue
            jobs.append((f"{v}__{r.trait_key}__{r.pgs_id}",
                         [L.C.PYTHON, os.path.join(HERE, "run_variant.py"), "--variant", v, "--trait", r.trait_key,
                          "--score", r.pgs_id]))
    print(f"[sens] {len(jobs)} 個工作,同時 {a.max_procs} 個", flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()

    def run(job):
        name, cmd = job
        t = time.time()
        with open(os.path.join(logd, f"{name}.log"), "w") as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=HERE)
        return name, rc, time.time() - t

    fails = []
    with ThreadPoolExecutor(a.max_procs) as ex:
        for i, f in enumerate(as_completed([ex.submit(run, j) for j in jobs])):
            name, rc, dt = f.result()
            if rc:
                fails.append(name)
            print(f"[sens] {i + 1}/{len(jobs)} {name} rc={rc} {dt:.0f}s(累計 {time.time() - t0:.0f}s)", flush=True)
    print(f"[sens] 完成;失敗 {len(fails)}:{', '.join(fails)}", flush=True)
    if fails:
        sys.exit(1)   # 有失敗的工作時以非零碼結束,讓 run_all.sh 停下


if __name__ == "__main__":
    main()
