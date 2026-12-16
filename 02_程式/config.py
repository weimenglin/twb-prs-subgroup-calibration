#!/usr/bin/env python3
"""所有路徑與固定常數集中於此(分析計畫第 13 節)。其他程式一律 import 這個檔,不自行寫死路徑。"""
import os

SEED = 20261207
MIN_CELL = 10                      # 任何輸出中人數 < 10 的格子遮蔽
N_BOOT = 1000
N_FOLDS = 5

PROJECT = "/mnt/d/aris/twb_prs_calibration"
CODE = os.path.join(PROJECT, "02_程式")
MID = os.path.join(PROJECT, "03_中間結果")          # 只放彙總結果
PRS_SURVEY = os.path.join(MID, "prs_survey")
INVENTORY = os.path.join(MID, "twb_inventory")
SELECTED = os.path.join(PRS_SURVEY, "prs_selected.csv")
SCORE_DIR = os.path.join(PROJECT, "00_外部下載")    # 公開計分檔(非個人資料)
SCORE_PGS = os.path.join(SCORE_DIR, "pgs_catalog")
SCORE_TPMI = os.path.join(SCORE_DIR, "tpmi_pheweb")

RAW = "/mnt/f/TaiwanBioBank 資料集"                 # 原始資料:唯讀,不可修改
ZIPDIR = os.path.join(RAW, "04. chromosome")
WORK = os.path.expanduser("~/twb_work")             # 工作副本(唯讀使用)
GENO = os.path.join(WORK, "geno")
PHENO_NEW = os.path.join(WORK, "pheno", "new")
CODEBOOK = os.path.join(WORK, "pheno", "codebook")
DERIVED = os.path.join(WORK, "derived", "prs_calib")  # 個人層級衍生檔只能寫在這裡
PRIOR_REL_PAIRS = os.path.join(WORK, "derived", "imputed", "rel_pairs.parquet")  # 10.6 用,唯讀
PYTHON = os.path.join(WORK, "venv", "bin", "python")

for _d in (MID, SCORE_PGS, SCORE_TPMI, DERIVED):
    os.makedirs(_d, exist_ok=True)
