#!/usr/bin/env python3
"""產生 04_表圖/README.md:每張表圖的來源檔與產生函式(由 tables/、figures/ 的 _registry.json 整理)。"""
import os

import tf_common as T


def _order(e):
    try:
        return float(e.get("order", 0))
    except (TypeError, ValueError):
        return 9999.0


def write_readme():
    tr = sorted(T.load_registry("tables").values(), key=_order)
    fr = T.load_registry("figures")

    def fkey(e):
        i = e["id"].replace("Figure ", "")
        s = 1 if i.startswith("S") else 0
        num = "".join(ch for ch in i.lstrip("S") if ch.isdigit())
        return (s, int(num or 0), i)
    fr = sorted(fr.values(), key=fkey)
    idx = T.analysis_index()
    n_ok = sum(v["status"] == "complete" for v in idx.values())
    L = []
    L.append("# 04_表圖:論文表與圖(分析計畫第 11 節)\n")
    L.append(f"- 產生時間:{T.now()};產生程式:`02_程式/08_tables_figures/make_all.py`(單一入口)。")
    L.append(f"- 主分析結果完整的 性狀 × 分數:{n_ok} / {len(idx)};其餘在表中標示 `{T.NYP}`(不填任何值)。"
             "逐分數狀態見 `completeness_check.csv`。")
    L.append("- 只含彙總值;人數 1–9 的格一律為 `<10`;散布圖一律為分箱密度。遮蔽掃描結果:`mask_scan.csv`(空白 = 通過;"
             "`info:` 開頭者僅為大表提示)。讀檔紀錄(含略過的不完整檔):`read_log.csv`。")
    L.append("- 表的欄名與內容為英文;來源檔中的中文自由文字原樣保留,欄名加註 `[original text]` 或 `(original)`,投稿前需翻譯。")
    L.append("- `Results_tables.xlsx`:第一個工作表為目錄,之後每張表一個工作表;超過 200,000 列的表只放在 CSV(目錄中註明)。\n")
    L.append("## 重跑\n")
    L.append("```bash\ncd /mnt/d/aris/twb_prs_calibration/02_程式/08_tables_figures\n"
             "~/twb_work/venv/bin/python make_all.py                  # 全部\n"
             "~/twb_work/venv/bin/python make_all.py --only table3,fig2   # 指定項目(之後仍重建 Excel、README、檢核)\n"
             "~/twb_work/venv/bin/python tests/test_spotcheck.py       # 隨機抽 30 個數字回查來源檔\n```\n")
    L.append("全部 69 個分數的主分析完成、且 lead 重跑 `06_analysis/aggregate_inference.py`(及 compare_sources、power_s16 等彙整)"
             "之後,直接重跑 `make_all.py` 即可,不需改程式。\n")
    L.append("## 表\n")
    L.append("| 表 | 檔案 | 標題 | 來源檔 | 產生函式 | 列數 |")
    L.append("|---|---|---|---|---|---|")
    for e in tr:
        L.append(f"| {e['id']} | `{e['file']}` | {e['title']} | {'<br>'.join('`' + s + '`' for s in e['sources'])} | "
                 f"`{e['function']}` | {e['n_rows']} |")
    L.append("\n## 圖\n")
    L.append("每張圖:`figures/<檔名>.png`(300 dpi)、`.pdf`(向量)、作圖資料 `figures/data/<檔名>.csv`。\n")
    L.append("| 圖 | 檔名 | 標題 | 來源檔 | 產生函式 |")
    L.append("|---|---|---|---|---|")
    for e in fr:
        L.append(f"| {e['id']} | `{os.path.splitext(e['png'])[0]}` | {e['title']} | "
                 f"{'<br>'.join('`' + s + '`' for s in e['sources'])} | `{e['function']}` |")
    L.append("\n## 圖說(草稿)\n")
    for e in fr:
        L.append(f"- **{e['id']}**:{e['caption']}")
    L.append("\n## 版面約定\n")
    L.append("- 來源類別三色固定(Okabe–Ito):Taiwan (TPMI) #E69F00、East Asian #0072B2、European or multi-ancestry #009E73。")
    L.append("- 主文森林圖、熱圖、十分位圖只放各性狀的代表分數(計畫第 1 節的選法,由 `inference_judgments_representative.csv` 提供);"
             "全部分數的版本為補充圖 S8(對應圖 2)、S9(對應圖 3)、S10(對應圖 4)。S8–S10 不在計畫第 11 節的補充圖清單(S1–S7)中,"
             "是計畫所列主文圖 2–4 的完整版(69 個分數無法在主文圖中清楚呈現),圖說中亦已註明。")
    L.append("- 「人數不足,未分析」= 灰底斜線;「結果尚未產生」= 白底交叉線;判讀「效應過弱」= 白底反斜線。")
    L.append("- 覆蓋率熱圖:以 0.90 為中心的發散色階(0.84–0.96 截斷),色條上框出 0.88–0.92;點估計在範圍外者以粗框標示(僅描述,判讀見圖 6)。")
    L.append("- TPMI 分數一律加註「Unidentifiable individual-level overlap with TWB; non-confirmatory」。")
    with open(os.path.join(T.OUT, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
