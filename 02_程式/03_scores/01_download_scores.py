#!/usr/bin/env python3
"""下載入選 PRS 計分檔(分析計畫 2.4、附錄 A;使用者 2026-12-08 同意)。

1. PGS Catalog 已調和 GRCh38 檔:prs_selected.csv 中 in_study == "yes" 的 69 個分數。
   網址:https://ftp.ebi.ac.uk/pub/databases/spot/pgs/scores/<ID>/ScoringFiles/Harmonized/<ID>_hmPOS_GRCh38.txt.gz
   同目錄的官方 .md5 先下載,用來核對。
2. TPMI PheWeb 三個先導性狀(身高 HT、BMI、LDL-C)的計分檔:https://pheweb.ibms.sinica.edu.tw/download/prs/<代碼>
   該站有下載限額:檔案一旦存在就不再下載(不論雜湊),絕不重複請求。

可重跑:PGS 檔已存在且 MD5 與官方 .md5 相符者跳過;TPMI 檔已存在者跳過;
TPMI 先前下載失敗者預設不重試(避免占用限額),需明確加 --retry-tpmi 才重試。
序列下載;失敗重試最多 3 次(間隔遞增)。
輸出:03_中間結果/scores_check/download_log.csv(每檔一列,保留首次下載時間)。

不碰任何 TWB 個人層級資料。執行:~/twb_work/venv/bin/python -I 01_download_scores.py
"""
import csv
import datetime as dt
import hashlib
import os
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, "/mnt/d/aris/twb_prs_calibration/02_程式")
import config  # noqa: E402

import pandas as pd  # noqa: E402

OUT_DIR = os.path.join(config.MID, "scores_check")
LOG = os.path.join(OUT_DIR, "download_log.csv")
UA = "Python-urllib/3"
PGS_URL = "https://ftp.ebi.ac.uk/pub/databases/spot/pgs/scores/{id}/ScoringFiles/Harmonized/{id}_hmPOS_GRCh38.txt.gz"
TPMI_URL = "https://pheweb.ibms.sinica.edu.tw/download/prs/{code}"
# 先導性狀:PheWeb 代碼(由 PheWeb 公開表型清單 raw/pheweb_phenotypes_api.json 查得)↔ PGS Catalog 中入選的 TPMI 分數
TPMI_PILOT = [("HT", "身高", "PGS019823"), ("BMI", "BMI", "PGS019815"), ("LDL-C", "LDL-C", "PGS019825")]
MAX_TRY = 3
FIELDS = ["source", "id", "pgs_id_compare", "trait", "url", "local_path", "status", "download_time_utc",
          "bytes", "md5", "sha256", "official_md5", "md5_match", "content_type", "note"]


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def hashes(path):
    m, s = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            m.update(b)
            s.update(b)
    return m.hexdigest(), s.hexdigest()


def fetch(url, dest=None, max_try=MAX_TRY):
    """dest=None 時回傳內容 bytes;否則串流寫入 dest.part 後改名。回傳 (bytes 或 None, headers)。"""
    last = None
    for k in range(1, max_try + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                hdr = dict(r.headers)
                if dest is None:
                    return r.read(), hdr
                tmp = dest + ".part"
                with open(tmp, "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                exp = hdr.get("Content-Length")
                if exp is not None and os.path.getsize(tmp) != int(exp):
                    raise IOError(f"size {os.path.getsize(tmp)} != Content-Length {exp}")
                os.replace(tmp, dest)
                return None, hdr
        except urllib.error.HTTPError as e:
            try:
                body = e.read(300).decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                body = ""
            body = " ".join(body.split())[:200]
            last = f"HTTP {e.code}" + (f" [{body}]" if body else "")
            if e.code in (403, 404, 429):
                break  # 不存在、拒絕或限額:不重試
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
        if k < max_try:
            time.sleep(10 * k)
    raise RuntimeError(last)


def load_log():
    if not os.path.exists(LOG):
        return {}
    with open(LOG, newline="", encoding="utf-8") as f:
        return {(r["source"], r["id"]): r for r in csv.DictReader(f)}


def save_log(log):
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = sorted(log.values(), key=lambda r: (r["source"], r["id"]))
    with open(LOG + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    os.replace(LOG + ".tmp", LOG)


def do_pgs(row, log):
    pid, trait = row["pgs_id"], row["trait"]
    url = PGS_URL.format(id=pid)
    dest = os.path.join(config.SCORE_PGS, f"{pid}_hmPOS_GRCh38.txt.gz")
    md5_path = dest + ".md5"
    old = log.get(("pgs_catalog", pid), {})
    rec = {"source": "pgs_catalog", "id": pid, "pgs_id_compare": pid, "trait": trait, "url": url,
           "local_path": dest, "note": ""}
    # 官方 md5
    try:
        if not os.path.exists(md5_path):
            txt, _ = fetch(url + ".md5")
            with open(md5_path, "wb") as f:
                f.write(txt)
        m = re.search(r"\b([0-9a-fA-F]{32})\b", open(md5_path, encoding="utf-8", errors="replace").read())
        official = m.group(1).lower() if m else ""
    except Exception as e:  # noqa: BLE001
        official = ""
        rec["note"] = f"官方 .md5 取得失敗:{e}"
    rec["official_md5"] = official

    if os.path.exists(dest) and official:
        md5, sha = hashes(dest)
        if md5 == official:
            rec.update(status="ok_skipped_existing", download_time_utc=old.get("download_time_utc", ""),
                       bytes=os.path.getsize(dest), md5=md5, sha256=sha, md5_match="yes",
                       content_type=old.get("content_type", ""))
            print(f"[skip] {pid} 已存在且 MD5 相符")
            return rec
        print(f"[redo] {pid} 已存在但 MD5 不符,重新下載")
    try:
        t = now()
        _, hdr = fetch(url, dest)
        md5, sha = hashes(dest)
        match = "yes" if official and md5 == official else ("no_official_md5" if not official else "no")
        rec.update(status="ok_downloaded" if match == "yes" else "downloaded_md5_" + match,
                   download_time_utc=t, bytes=os.path.getsize(dest), md5=md5, sha256=sha, md5_match=match,
                   content_type=hdr.get("Content-Type", ""))
        print(f"[get ] {pid} {rec['bytes']:,} bytes md5_match={match}")
    except Exception as e:  # noqa: BLE001
        rec.update(status="failed", download_time_utc=now(), md5_match="", note=(rec["note"] + f" 下載失敗:{e}").strip())
        print(f"[FAIL] {pid}: {e}")
    return rec


def sniff_ext(path):
    with open(path, "rb") as f:
        h = f.read(4)
    if h[:2] == b"\x1f\x8b":
        return ".gz"
    if h[:4] == b"PK\x03\x04":
        return ".zip"
    return ".txt"


def do_tpmi(code, trait, pid, log):
    url = TPMI_URL.format(code=code)
    old = log.get(("tpmi_pheweb", code), {})
    existing = [f for f in os.listdir(config.SCORE_TPMI)
                if f.startswith(f"TPMI_PheWeb_{code}.") and not f.endswith(".part")]
    rec = {"source": "tpmi_pheweb", "id": code, "pgs_id_compare": pid, "trait": trait, "url": url,
           "official_md5": "", "md5_match": "not_provided", "note": "PheWeb 未提供官方雜湊"}
    if not existing and old.get("status") == "failed" and "--retry-tpmi" not in sys.argv:
        rec.update(local_path="", status="failed", download_time_utc=old.get("download_time_utc", ""),
                   note=old.get("note", "") + ";先前失敗,本次未重試(限額網站;需 lead 決定後以 --retry-tpmi 重試)")
        print(f"[hold] TPMI {code} 先前失敗,未重試")
        return rec
    if existing:
        dest = os.path.join(config.SCORE_TPMI, existing[0])
        md5, sha = hashes(dest)
        same = (not old.get("md5")) or old.get("md5") == md5
        rec.update(local_path=dest, status="ok_skipped_existing" if same else "existing_changed_vs_log",
                   download_time_utc=old.get("download_time_utc", ""), bytes=os.path.getsize(dest), md5=md5,
                   sha256=sha, content_type=old.get("content_type", ""))
        print(f"[skip] TPMI {code} 已存在(不重新下載,避免占用限額)")
        return rec
    tmp_dest = os.path.join(config.SCORE_TPMI, f"TPMI_PheWeb_{code}.download")
    try:
        t = now()
        _, hdr = fetch(url, tmp_dest, max_try=2)  # 限額網站:最多 2 次
        dest = os.path.join(config.SCORE_TPMI, f"TPMI_PheWeb_{code}{sniff_ext(tmp_dest)}")
        os.replace(tmp_dest, dest)
        md5, sha = hashes(dest)
        cd = hdr.get("Content-Disposition", "")
        rec.update(local_path=dest, status="ok_downloaded", download_time_utc=t, bytes=os.path.getsize(dest),
                   md5=md5, sha256=sha, content_type=hdr.get("Content-Type", ""),
                   note=rec["note"] + (f";Content-Disposition: {cd}" if cd else ""))
        print(f"[get ] TPMI {code} {rec['bytes']:,} bytes")
    except Exception as e:  # noqa: BLE001
        rec.update(local_path="", status="failed", download_time_utc=now(), note=f"下載失敗:{e}")
        print(f"[FAIL] TPMI {code}: {e}")
    time.sleep(5)
    return rec  # 失敗者下次執行預設不重試


def main():
    sel = pd.read_csv(config.SELECTED, dtype=str)
    sel = sel[sel["in_study"] == "yes"]
    assert len(sel) == 69 and sel["pgs_id"].is_unique, (len(sel), "預期 69 個不重複的入選分數")
    log = load_log()
    # TPMI PheWeb 三檔先下(檔小;PGS Catalog 檔多且大)
    for code, trait, pid in TPMI_PILOT:
        log[("tpmi_pheweb", code)] = do_tpmi(code, trait, pid, log)
        save_log(log)
    for _, row in sel.iterrows():
        log[("pgs_catalog", row["pgs_id"])] = do_pgs(row, log)
        save_log(log)
    st = pd.Series([r["status"] for r in log.values()]).value_counts()
    tot = sum(int(r.get("bytes") or 0) for r in log.values())
    print(st.to_string())
    print(f"合計 {tot:,} bytes ({tot / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
