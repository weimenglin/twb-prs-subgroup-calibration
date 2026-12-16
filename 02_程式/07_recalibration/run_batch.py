#!/usr/bin/env python3
"""批次:對 prs_selected.csv(in_study = yes)的每個「性狀 × 分數」執行 run_recal.py 與 run_generalization.py。

用法:
  run_batch.py --synthetic [--workers 10] [--only recal|gen] [--scores PGS… ] [--r2-engine gbr|hgb] [--dry-run]
  run_batch.py --combine --synthetic          # 只合併已完成的各分數輸出
* 每個工作是一個獨立行程(OMP_NUM_THREADS=1;梯度提升本身單執行緒),以行程池平行;
  已有輸出(timing 檔)者略過,可中斷後續跑。記錄寫在 ~/twb_work/derived/prs_calib/recal_dev/logs(或 recalibration/logs)。
* 記憶體:每個行程約 0.4–0.6 GB(實測見回報);7 GB 的機器建議 --workers ≤ 10。
"""
import os
import sys
import glob
import argparse
import subprocess
import time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rc_common as RC  # noqa: E402

PY = RC.C.PYTHON


def jobs(a):
    d = pd.read_csv(RC.C.SELECTED)
    d = d[d.in_study == "yes"]
    inv = {v: k for k, v in RC.TRAIT_PRS_NAME.items()}
    d = d.assign(key=d.trait.map(inv))
    if d.key.isna().any():
        raise ValueError(f"無法對應的性狀:{sorted(set(d.trait[d.key.isna()]))}")
    if a.scores:
        d = d[d.pgs_id.isin(a.scores)]
    out = []
    P = RC.prefix(a.synthetic)
    for _, r in d.iterrows():
        common = ["--trait", r.key, "--score", r.pgs_id, "--r2-engine", a.r2_engine] + (["--synthetic"] if a.synthetic else [])
        if a.only in (None, "recal"):
            done = os.path.join(RC.out_dir("recal", a.synthetic), f"{P}recal_timing__{r.key}__{r.pgs_id}.csv")
            out.append(("recal", r.key, r.pgs_id, [PY, os.path.join(HERE, "run_recal.py")] + common, done))
        if a.only in (None, "gen"):
            done = os.path.join(RC.out_dir("gen", a.synthetic), f"{P}gen_timing__{r.key}__{r.pgs_id}.csv")
            out.append(("gen", r.key, r.pgs_id, [PY, os.path.join(HERE, "run_generalization.py")] + common, done))
    # 先跑數量性狀(有 R2,最久)
    out.sort(key=lambda j: (RC.trait_kind(j[1]) != "quant", j[0] != "gen"))
    return out


def run_one(job, logdir):
    kind, trait, pgs, cmd, done = job
    if os.path.exists(done):
        return (kind, trait, pgs, "略過(已完成)", 0.0)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t = time.perf_counter()
    with open(os.path.join(logdir, f"{kind}__{trait}__{pgs}.log"), "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return (kind, trait, pgs, "完成" if rc == 0 else f"失敗(結束碼 {rc})", time.perf_counter() - t)


def combine(synthetic):
    P = RC.prefix(synthetic)
    for kind in ("recal", "gen"):
        od = RC.out_dir(kind, synthetic)
        for part in ("subgroup", "compare", "params", "notes", "timing") + (("preprocessing",) if kind == "gen" else ()):
            fs = sorted(glob.glob(os.path.join(od, f"{P}{kind}_{part}__*.csv")))
            fs = [f for f in fs if "_smoke" not in f]
            if fs:
                df = pd.concat([pd.read_csv(f).assign(來源檔=os.path.basename(f)) for f in fs], ignore_index=True)
                RC.write_csv(df, os.path.join(od, f"{P}{kind}_{part}_ALL.csv"))
                print(f"  合併 {kind}_{part}:{len(fs)} 個檔")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--only", choices=["recal", "gen"])
    ap.add_argument("--scores", nargs="*")
    ap.add_argument("--r2-engine", choices=["gbr", "hgb"], default="hgb")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--combine", action="store_true")
    a = ap.parse_args()
    if a.combine:
        combine(a.synthetic)
        return
    J = jobs(a)
    print(f"工作數 {len(J)}(數量性狀分數 {len({j[2] for j in J if RC.trait_kind(j[1]) == 'quant'})}、"
          f"二元 {len({j[2] for j in J if RC.trait_kind(j[1]) == 'binary'})})", flush=True)
    if a.dry_run:
        for j in J:
            print(" ", j[0], j[1], j[2])
        return
    logdir = os.path.join(RC.der_dir(a.synthetic), "logs")
    os.makedirs(logdir, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(lambda j: run_one(j, logdir), J):
            print(" ", *r[:4], f"{r[4]:.0f} 秒", flush=True)
            rows.append(r)
    st = pd.DataFrame(rows, columns=["工作", "性狀", "分數", "狀態", "秒"])
    RC.write_csv(st, os.path.join(RC.out_dir("recal", a.synthetic), f"{RC.prefix(a.synthetic)}batch_status.csv"))
    combine(a.synthetic)
    nfail = int((st["狀態"] != "完成").sum())
    if nfail:
        print(f"失敗 {nfail} 個工作", flush=True)
        sys.exit(1)   # 讓 run_all.sh 停下


if __name__ == "__main__":
    main()
