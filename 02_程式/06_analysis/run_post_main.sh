#!/bin/bash
# 主分析完成後的彙整步驟(9.3 彙整、9.5、9.4、表 S5、10.9、表 S16、圖 S1/S2 的彙總)。一次一個行程。
set -euo pipefail
cd "$(dirname "$0")"
PY=~/twb_work/venv/bin/python
export PRS_SCORE_TAG=all
$PY aggregate_inference.py
$PY compare_sources.py
$PY missing_by_subgroup.py
$PY batch_icc.py
$PY power_s16.py
$PY fig_aggregates.py
$PY - <<'P'
import subprocess, sys, pandas as pd
sys.path.insert(0, '..'); import config, an_lib
sel = pd.read_csv(config.SELECTED); sel = sel[sel.in_study == 'yes']
import glob, json, os, re
bad = 0
pat = re.compile(r'^[a-z0-9]+__PGS\d+__meta\.json$')   # 只取正式檔名(不含 _diag4 等標記)
metas = sorted(m for m in glob.glob(config.MID + '/analysis/*__meta.json') if pat.match(os.path.basename(m)))
if not metas:
    print('找不到主分析的 meta.json'); sys.exit(1)
for m in metas:
    t, s = os.path.basename(m).split('__')[:2]
    r = subprocess.run([sys.executable, 'interaction_94.py', '--trait', t, '--score', s], capture_output=True, text=True)
    print(t, s, r.returncode, r.stderr[-200:] if r.returncode else '')
    bad += (r.returncode != 0)
print(f'9.4:{len(metas)} 個,失敗 {bad}')
sys.exit(1 if bad else 0)
P
