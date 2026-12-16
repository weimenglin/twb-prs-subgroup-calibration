#!/usr/bin/env python3
"""批次執行全部入選分數(prs_selected.csv,in_study = yes;69 個)的主分析。

每個「性狀 × PRS」一個子行程(run_main.py,單執行緒 BLAS),以行程池平行;二元性狀(較慢)先排。
同時執行的行程數預設 = min(--max-procs, 可用記憶體 / --mem-per-proc)。已有 meta.json 者跳過(--force 重跑)。
記錄寫到 ~/twb_work/derived/prs_calib/analysis[_dev]/logs/。
用法:
  run_batch.py [--synthetic] [--nboot 1000] [--max-procs 10] [--mem-per-proc-gb 0.7] [--only t1,t2] [--force]
  已完成的判定:meta.json 存在且其分數檔 tag 與目前會選用的 tag(PRS_SCORE_TAG → all → pilot)相同;
  所以全分數 all 檔產生後,以 PRS_SCORE_TAG=all 執行會重跑先導 9 個(--force 則全部重跑)。
  正式執行(lead 接上真實分數後):run_batch.py --nboot 1000
"""
import os
import sys
import time
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_lib as L  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def avail_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    return 4.0


def done_with_current_tag(meta_path, pgs_id, variant_set="S", synthetic=False):
    """已完成 = meta.json 存在,且(真實分數時)其分數檔 tag 與目前會選用的 tag 相同。
    全分數計分完成、以 PRS_SCORE_TAG=all 重跑時,先導分數(tag = pilot)會因此重跑。"""
    if not os.path.exists(meta_path):
        return False
    if synthetic:
        return True
    try:
        m = json.load(open(meta_path, encoding="utf-8"))
        used = (m.get("score_source") or {}).get("tag")
        cur, _, _ = L.resolve_score_file(pgs_id, variant_set)
        return used == cur
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--nboot", type=int, default=L.C.N_BOOT)
    ap.add_argument("--max-procs", type=int, default=10)
    ap.add_argument("--mem-per-proc-gb", type=float, default=0.7)
    ap.add_argument("--only", default="", help="只跑這些性狀(逗號分隔)")
    ap.add_argument("--scores", default="", help="只跑這些分數(逗號分隔)")
    ap.add_argument("--diag-random4", type=int, default=0,
                    help="對先導性狀與二元性狀(各取代表分數,無獨立分數者取 TPMI)加做隨機四組診斷(計畫:200)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    mid, der = L.out_dirs(a.synthetic)
    logd = os.path.join(der, "logs")
    os.makedirs(logd, exist_ok=True)
    sel = L.selected_scores()
    if a.only:
        sel = sel[sel.trait_key.isin(a.only.split(","))]
    if a.scores:
        sel = sel[sel.pgs_id.isin(a.scores.split(","))]
    sel = sel.assign(_bin=sel.trait_key.map(lambda t: 0 if L.trait_type(t) == "binary" else 1)).sort_values(["_bin", "trait_key"])
    pilot = {"height", "bmi", "ldl"}
    # 隨機四組診斷只對每個先導/二元性狀的一個分數做:代表分數(第 1 節的順序);沒有獨立分数者用 TPMI
    from aggregate_inference import representative
    allsel = L.selected_scores()
    diag_score = dict(representative(allsel))
    for _, r in allsel[allsel.category == "a"].iterrows():
        diag_score.setdefault(r.trait_key, r.pgs_id)
    jobs = []
    for _, r in sel.iterrows():
        prefix = (L.SYNTH_PREFIX if a.synthetic else "") + f"{r.trait_key}__{r.pgs_id}"
        if not a.force and done_with_current_tag(os.path.join(mid, f"{prefix}__meta.json"), r.pgs_id, synthetic=a.synthetic):
            continue
        cmd = [L.C.PYTHON if os.path.exists(L.C.PYTHON) else sys.executable, os.path.join(HERE, "run_main.py"),
               "--trait", r.trait_key, "--score", r.pgs_id, "--nboot", str(a.nboot)]
        if a.synthetic:
            cmd.append("--synthetic")
        if a.diag_random4 and (r.trait_key in pilot or L.trait_type(r.trait_key) == "binary") \
                and diag_score.get(r.trait_key) == r.pgs_id:
            cmd += ["--diag-random4", str(a.diag_random4)]
        jobs.append((prefix, cmd))
    nproc = max(1, min(a.max_procs, int(avail_gb() / a.mem_per_proc_gb)))
    print(f"[batch] {len(jobs)} 個工作;同時 {nproc} 個行程(可用記憶體 {avail_gb():.1f} GB)", flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()

    def run(job):
        prefix, cmd = job
        t = time.time()
        with open(os.path.join(logd, f"{prefix}.log"), "w") as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=HERE)
        return prefix, rc, time.time() - t

    fails = []
    with ThreadPoolExecutor(nproc) as ex:
        futs = [ex.submit(run, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            prefix, rc, dt = f.result()
            if rc != 0:
                fails.append(prefix)
            print(f"[batch] {i + 1}/{len(jobs)} {prefix} rc={rc} {dt:.0f}s(累計 {time.time() - t0:.0f}s)", flush=True)
    print(f"[batch] 完成;失敗 {len(fails)}:{', '.join(fails)}", flush=True)
    if fails:
        sys.exit(1)   # 有失敗的工作時以非零碼結束,讓 run_all.sh 停下


if __name__ == "__main__":
    main()
