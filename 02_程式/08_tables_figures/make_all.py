#!/usr/bin/env python3
"""表與圖的單一入口(分析計畫第 11 節)。

用法:
  ~/twb_work/venv/bin/python make_all.py                     # 全部表、圖、Excel、README、完整性與遮蔽掃描
  ~/twb_work/venv/bin/python make_all.py --only table3,fig2  # 只重做指定項目(之後仍重建 Excel、README 與檢核)
  ~/twb_work/venv/bin/python make_all.py --list              # 列出項目
項目名稱:table1–table4、tableS1–tableS20、fig1–fig6、figS1–figS10;另有 xlsx、readme、checks。
只讀 03_中間結果/ 下的彙總檔;結果檔缺或正在被覆寫時,表中標示 "Not yet produced",不填任何值。
單行程;結束時印出每一項的成敗與峰值記憶體。任何一項失敗時結束碼為 1。
"""
import os
import sys
import time
import argparse
import resource
import traceback
import warnings
import gc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tf_common as T  # noqa: E402
import tables_main  # noqa: E402
import tables_supp  # noqa: E402
import figures  # noqa: E402
import make_xlsx  # noqa: E402
import checks  # noqa: E402
import readme  # noqa: E402
import key_numbers  # noqa: E402

ITEMS = {**tables_main.TABLES, **tables_supp.TABLES, **figures.FIGURES}


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="逗號分隔的項目名稱")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--skip-checks", action="store_true")
    a = ap.parse_args()
    if a.list:
        print("\n".join(list(ITEMS) + ["keynumbers", "xlsx", "readme", "checks"]))
        return 0
    only = [x.strip() for x in a.only.split(",") if x.strip()]
    unknown = [x for x in only if x not in ITEMS and x not in ("xlsx", "readme", "checks", "keynumbers")]
    if unknown:
        print(f"未知項目:{unknown};用 --list 查看")
        return 2
    todo = [k for k in ITEMS if not only or k in only]
    if not only:
        # 完整重跑:先清掉上次的表圖與登錄檔(只清 04_表圖/ 內本程式產生的檔),避免留下過期結果
        import glob
        for pat in ("tables/*.csv", "tables/_registry.json", "figures/*.png", "figures/*.pdf", "figures/_registry.json",
                    "figures/data/*.csv"):
            for f in glob.glob(os.path.join(T.OUT, pat)):
                os.remove(f)
    status = []
    print(f"輸出資料夾:{T.OUT}{'(開發模式:合成結果)' if T.DEV else ''}")
    g = T.guard_analysis_set()
    print(f"主分析結果集檢查:{g}")
    idx = T.analysis_index()
    n_ok = sum(v["status"] == "complete" for v in idx.values())
    print(f"主分析結果:{n_ok}/{len(idx)} 個 性狀 × 分數 完整;其餘標示 {T.NYP}")
    for k in todo:
        t0 = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                ITEMS[k]()
            status.append((k, "ok", time.time() - t0, ""))
        except Exception as e:  # noqa: BLE001
            status.append((k, "FAILED", time.time() - t0, repr(e)))
            traceback.print_exc()
        figures.plt.close("all")
        figures._EST.clear()
        figures._DEC = None
        gc.collect()
        print(f"  {k:<8} {status[-1][1]:<6} {status[-1][2]:6.1f}s  peak {peak_mb():.0f} MB")
    for k, f in (("keynumbers", key_numbers.write_key_numbers), ("xlsx", make_xlsx.build), ("readme", readme.write_readme)):
        if only and k not in only and not todo:
            continue
        t0 = time.time()
        try:
            f()
            status.append((k, "ok", time.time() - t0, ""))
        except Exception as e:  # noqa: BLE001
            status.append((k, "FAILED", time.time() - t0, repr(e)))
            traceback.print_exc()
        print(f"  {k:<8} {status[-1][1]:<6} {status[-1][2]:6.1f}s  peak {peak_mb():.0f} MB")
    if not a.skip_checks:
        t0 = time.time()
        try:
            comp, miss_traits = checks.completeness()
            f, ok = checks.mask_scan()
            n_present = (comp["Table 3"] == "Present").sum()
            print(f"  completeness: Table 3 有結果 {n_present}/69;表 3 缺少的性狀:{miss_traits or '無'}")
            print(f"  mask scan:{'通過' if ok else '未通過'}(問題 {int((~f.issue.str.startswith('info')).sum())} 項;見 mask_scan.csv)")
            status.append(("checks", "ok" if ok and not miss_traits else "FAILED", time.time() - t0, ""))
        except Exception as e:  # noqa: BLE001
            status.append(("checks", "FAILED", time.time() - t0, repr(e)))
            traceback.print_exc()
    T.write_read_log()
    bad = [s for s in status if s[1] != "ok"]
    print(f"完成:{len(status) - len(bad)} 項成功,{len(bad)} 項失敗;峰值記憶體 {peak_mb():.0f} MB")
    for s in bad:
        print("  失敗:", s[0], s[3])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
