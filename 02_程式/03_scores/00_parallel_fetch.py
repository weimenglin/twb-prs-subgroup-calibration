#!/usr/bin/env python3
"""EBI 對單一連線限速(實測約 15 KB/s),所以用 4 條連線平行、可續傳地抓 69 個已調和計分檔。
先導性狀(身高、BMI、LDL-C)優先。抓完後請執行 01_download_scores.py(會核對官方 MD5 並寫 download_log.csv)
與 02_verify_scores.py。只抓使用者已同意的 PGS Catalog 檔。"""
import os, sys, subprocess, datetime as dt, csv
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
import pandas as pd
URL = "https://ftp.ebi.ac.uk/pub/databases/spot/pgs/scores/{id}/ScoringFiles/Harmonized/{id}_hmPOS_GRCh38.txt.gz"
sel = pd.read_csv(config.SELECTED); sel = sel[sel.in_study == "yes"]
sel["pilot"] = sel.trait.isin(["身高", "BMI", "LDL-C"])
sel = sel.sort_values(["pilot", "n_variants"], ascending=[False, True])
TLOG = os.path.join(config.MID, "scores_check", "parallel_fetch_times.csv")
def get(pid):
    dest = os.path.join(config.SCORE_PGS, f"{pid}_hmPOS_GRCh38.txt.gz")
    if os.path.exists(dest):
        return pid, "exists"
    part = dest + ".part"
    for k in range(8):
        r = subprocess.run(["curl", "-sS", "-f", "-L", "-C", "-", "--retry", "3", "--speed-time", "120", "--speed-limit", "500",
                            "-A", "curl", "-o", part, URL.format(id=pid)], capture_output=True, text=True)
        if r.returncode == 0:
            os.replace(part, dest)
            with open(TLOG, "a") as f:
                f.write(f"{pid},{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ},{os.path.getsize(dest)}\n")
            return pid, "ok"
    return pid, "FAILED " + r.stderr.strip()[-200:]
with ThreadPoolExecutor(4) as ex:
    for pid, st in ex.map(get, sel.pgs_id.tolist()):
        print(pid, st, flush=True)
