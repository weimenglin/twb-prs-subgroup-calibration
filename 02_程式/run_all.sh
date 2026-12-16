#!/bin/bash
# 單一入口:從原始資料重跑出全部彙總結果、表與圖(分析計畫第 13 節)。
# 前提見同資料夾的 README_重現.md(資料存取權、路徑、環境、已同意的下載)。
# 用法:bash run_all.sh [起始步驟編號,預設 0]   例:bash run_all.sh 4
# 各步驟可重跑;耗時長的批次步驟會略過已完成的工作。全程約 45–55 小時(12 核、約 8 GB 記憶體)。
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/twb_work/venv/bin/python}
START=${1:-0}
export PRS_SCORE_TAG=all RECAL_SCORE_TAG=all RECAL_ALLOW_REAL_SCORES=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
step() { [ "$1" -ge "$START" ]; }

if step 0; then   # 0 盤點(彙總)與 PRS 選分;檢定力表
  (cd 00_inventory && for s in 01_geno_files 02_combined_check 03_samples_link 04_pheno 05_read_speed; do $PY $s.py; done)
  $PY 01_prs_selection/select_prs.py
  $PY 02_power/power_table.py
fi
if step 1; then   # 1 表型表與凍結的人數表(計分之前)
  $PY 04_phenotype/01_build_analysis_table.py
  $PY 04_phenotype/02_frozen_table.py
  $PY 04_phenotype/lead_check/recheck_binary.py
fi
if step 2; then   # 2 下載並核對 69 個計分檔(需使用者同意;EBI 單連線限速,故用平行續傳)
  $PY 03_scores/00_parallel_fetch.py
  $PY -I 03_scores/01_download_scores.py     # 核對官方 MD5,寫 download_log.csv
  $PY -I 03_scores/02_verify_scores.py
  # 03_build_phenotype_mapping.py 與 04_build_published_performance.py 由人工查核後的對照資料產生表 S3、S3b(見 README)
fi
if step 3; then   # 3 計分(先合成測試,再串流兩種晶片;約 2.5 小時,峰值約 5.6 GB,期間不要跑其他工作)
  $PY 05_scoring/tests/run_tests.py
  (cd 05_scoring && $PY run_scoring.py --scores all --chip both)
  $PY 05_scoring/tests/test_dualchip.py
  $PY 05_scoring/dualchip.py --scores all
  $PY 06_analysis/lead_check/pilot_direction.py all
fi
if step 4; then   # 4 主分析(1,000 次重抽;約 5 小時)與彙整
  (cd 06_analysis && $PY run_batch.py --nboot 1000 --max-procs 9)
  bash 06_analysis/run_post_main.sh          # 9.3 彙整、9.5、表 S5、10.9、表 S16、圖 S1/S2 彙總、9.4
  $PY 06_analysis/lead_check/binary_check.py
  $PY 06_analysis/lead_check/egfr_direction_check.py
  $PY 06_analysis/posthoc_covariate_only.py  # 事後分析
fi
if step 5; then   # 5 重新校準與內部泛化(約 4 小時)
  (cd 07_recalibration && $PY run_batch.py --workers 5)
fi
if step 6; then   # 6 敏感度分析(約 17 小時)與彙整
  mkdir -p "$HOME/twb_work/logs"
  SENS_LOG="$HOME/twb_work/logs/sens_batch_$(date +%Y%m%d_%H%M%S).out"
  (cd 06_analysis && $PY run_sensitivity_batch.py --max-procs 9 2>&1 | tee "$SENS_LOG" && $PY sensitivity_summary.py \
     && $PY posthoc_review2.py manifest --logs "$SENS_LOG")   # 執行清單以本次批次記錄對帳(pipefail 會傳回批次的失敗碼)
fi
if step 7; then   # 7 隨機四組檢定診斷(約 15 小時);逐分數檔移出主結果資料夾
  (cd 06_analysis && $PY run_diag_batch.py --max-procs 3 && $PY aggregate_inference.py --tag _diag4)
  M=../03_中間結果; mkdir -p $M/analysis_diag4
  mv $M/analysis/*_diag4__* $M/analysis_diag4/ 2>/dev/null || true
  for f in $M/analysis/inference_diag4_family* $M/analysis/inference_diag4_judg* $M/analysis/inference_diag4_worse*; do [ -e "$f" ] && mv "$f" $M/analysis_diag4/; done
fi
if step 8; then   # 8 事後診斷(Codex 第二次審查後新增;見計畫第 12 節)
  [ -f 06_analysis/run_posthoc_diagnostics.sh ] && bash 06_analysis/run_posthoc_diagnostics.sh
fi
if step 9; then   # 9 表、圖、Excel 與檢核
  (cd 08_tables_figures && $PY make_all.py && $PY tests/test_spotcheck.py && $PY tests/test_spotcheck.py --seed 7)
fi
echo "完成。論文與簡報的產生程式在 ../05_最終交付/_build 與 _build_slides(見 README_重現.md)。"
