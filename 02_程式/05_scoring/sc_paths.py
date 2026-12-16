#!/usr/bin/env python3
"""計分引擎的路徑與常數(PRS 計分工作包;分析計畫 6.1–6.5、8.5、10.2、10.3)。

一般路徑一律取自 02_程式/config.py;本檔只新增 config.py 沒有、計分才需要的常數
(在回報中列出,供 lead 決定是否併入 config.py):
  - CHIPS:兩種晶片插補檔的 bim/fam/infoscore 前綴與 zip 內 bed 的位置(沿用 00_inventory/common.py 的 F、ZIPS)
  - LAB_INFO、ANALYSIS_BASE:樣本表路徑
  - OUT_MID(彙總輸出)、DER_*(個人層級與位點層級衍生檔)、LOGDIR(進度紀錄)

測試時以 Ctx(overrides) 改寫全部路徑,走與真實資料完全相同的程式路徑。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

PILOT_TRAITS = ("身高", "BMI", "LDL-C")
INFO_MAIN, INFO_LO, INFO_HI = 0.8, 0.3, 0.9
SEED = config.SEED
MIN_CELL = config.MIN_CELL

# 位點集合 → 組成它的互斥「原子」(atom)。原子在 matching.py 定義:
#   A : 兩晶片比對到、非股向不明、兩邊 INFO 皆 ≥ 0.9
#   B : 兩晶片比對到、非股向不明、min INFO 在 [0.8, 0.9)
#   C1: 兩晶片比對到、非股向不明、min INFO 在 [0.3, 0.8),且本晶片 INFO ≥ 0.8
#   C2: 同上但本晶片 INFO < 0.8
#   D : 兩晶片比對到、股向不明、兩邊 INFO 皆 ≥ 0.8
#   E : 只在本晶片可用(本晶片比對到、非股向不明、本晶片 INFO ≥ 0.8),且不屬 A/B/C1
ATOMS = ("A", "B", "C1", "C2", "D", "E")
SETS = {
    "S": ("A", "B"),
    "S_info03": ("A", "B", "C1", "C2"),
    "S_info09": ("A",),
    "S_amb": ("A", "B", "D"),
    "S_chipmax": ("A", "B", "C1", "E"),
}
S_ATOMS = ("A", "B")
# 補值平均的版本:all = 該晶片檔全部樣本;其餘 = 8.5 各切分的訓練部分(只對 S 計算)
IMP_SPLITS = ("time", "twb2only", "loo_N", "loo_C", "loo_S", "loo_E")

CHIPS_REAL = {
    "TWB1": dict(
        prefix=os.path.join(config.GENO, "TWB1_imp", "TWB1.liftOverTohg38.impu.GP.20251211"),
        zip=os.path.join(config.ZIPDIR, "TWB1_imputed_GP_v20251211_n27585.zip"),
        member="imputed_GP_v20251211_n27585/TWB1.liftOverTohg38.impu.GP.20251211.bed",
    ),
    "TWB2": dict(
        prefix=os.path.join(config.GENO, "TWB2_imp", "TWB2.hg38.impu.GP.20251211"),
        zip=os.path.join(config.ZIPDIR, "TWB2_imputed_GP_v20251211_n119823.zip"),
        member="imputed_GP_v20251211_n119823/TWB2.hg38.impu.GP.20251211.bed",
    ),
}


class Ctx:
    """所有輸入輸出路徑。real 為預設;測試以 overrides 改寫。"""

    def __init__(self, **ov):
        self.chips = ov.get("chips", CHIPS_REAL)
        self.score_dir = ov.get("score_dir", config.SCORE_PGS)
        self.selected = ov.get("selected", config.SELECTED)
        self.score_check = ov.get("score_check", os.path.join(config.MID, "scores_check", "score_file_check.csv"))
        self.lab_info = ov.get("lab_info", os.path.join(config.PHENO_NEW, "lab_info.csv"))
        self.analysis_base = ov.get("analysis_base", os.path.join(config.DERIVED, "analysis_base.parquet"))
        self.out_mid = ov.get("out_mid", os.path.join(config.MID, "scoring"))
        self.der = ov.get("der", config.DERIVED)
        self.logdir = ov.get("logdir", os.path.join(config.WORK, "logs"))
        self.is_test = ov.get("is_test", False)
        self.block = ov.get("block", None)          # 每次 GEMM 的位點數(None = 依樣本數自動)
        self.read_rows = ov.get("read_rows", None)  # 每次從 zip 讀入的位點數
        self.threads = ov.get("threads", 8)
        for d in (self.out_mid, self.der_scores, self.der_match, self.der_check, self.logdir):
            os.makedirs(d, exist_ok=True)

    @property
    def der_scores(self):
        return os.path.join(self.der, "scores")

    @property
    def der_match(self):
        return os.path.join(self.der, "scores", "match")

    @property
    def der_check(self):
        return os.path.join(self.der, "scores", "check")

    def score_file(self, pgs):
        return os.path.join(self.score_dir, f"{pgs}_hmPOS_GRCh38.txt.gz")
