#!/bin/bash
# 事後診斷(Codex 第二次審查後新增;計畫第 12 節 2026-12-10)。只讀既有結果與重抽值,不覆寫主分析。
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/twb_work/venv/bin/python}
export PRS_SCORE_TAG=all OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY posthoc_covariate_only.py
for c in failfrac kin centering fixedm0 covcells rint; do $PY posthoc_review2.py $c; done
# 執行清單:可用 SENS_LOGS 指定敏感度批次記錄(空白分隔);未指定時用預設的兩份歷史記錄
if [ -n "${SENS_LOGS:-}" ]; then $PY posthoc_review2.py manifest --logs $SENS_LOGS; else $PY posthoc_review2.py manifest; fi
