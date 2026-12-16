#!/usr/bin/env python3
"""把 tables/ 下的全部表(依 _registry.json)彙整成 Results_tables.xlsx。

第一個工作表為目錄(表號、標題、來源檔、產生時間、列數、CSV 檔);之後每張表一個工作表(凍結首列、欄寬依內容)。
只寫數值與文字,不寫公式。以 openpyxl 的 write-only 模式串流寫出(記憶體上限考量)。
超過 XLSX_MAX_ROWS 列的表,工作表只放一列說明,完整內容在 CSV(目錄中註明)。
"""
import os
import re

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter

import tf_common as T

XLSX_MAX_ROWS = 200_000
XLSX = os.path.join(T.OUT, "Results_tables.xlsx")


def sheet_name(tid, used):
    s = tid.replace("Table ", "T").replace(" ", "")
    s = re.sub(r"[\[\]\*\?/\\:]", "", s)[:31]
    k, base = 1, s
    while s in used:
        k += 1
        s = f"{base[:28]}_{k}"
    used.add(s)
    return s


def _val(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return "Yes" if v else "No"
    return v


def _order_key(e):
    o = e.get("order", 0)
    try:
        return float(o)
    except (TypeError, ValueError):
        return 9999.0


def build():
    reg = T.load_registry("tables")
    entries = sorted(reg.values(), key=_order_key)
    wb = Workbook(write_only=True)
    toc = wb.create_sheet("Contents")
    used = {"Contents"}
    bold = Font(bold=True)
    hdr = ["Table", "Sheet", "Title", "Source files", "Generated", "Rows", "CSV file", "Note"]
    toc.freeze_panes = "A2"
    for i, w in enumerate([11, 10, 70, 60, 20, 9, 45, 60], start=1):
        toc.column_dimensions[get_column_letter(i)].width = w
    toc.append([WriteOnlyCell(toc, value=h) for h in hdr])
    names = {}
    for e in entries:
        names[e["id"]] = sheet_name(e["id"], used)
    toc_rows = []
    for e in entries:
        path = os.path.join(T.OUT, e["file"])
        note = e.get("note", "")
        if e["n_rows"] > XLSX_MAX_ROWS:
            note = (note + " " if note else "") + f"[Too large for the workbook ({e['n_rows']:,} rows): full table in the CSV file only.]"
        if e.get("original_text_columns"):
            note = (note + " " if note else "") + "[Columns marked [original text] keep the source text verbatim (Chinese).]"
        toc_rows.append([e["id"], names[e["id"]], e["title"], "; ".join(e["sources"]), e["generated"], e["n_rows"], e["file"], note])
    for r in toc_rows:
        toc.append(r)
    for e in entries:
        ws = wb.create_sheet(names[e["id"]])
        ws.freeze_panes = "A2"
        path = os.path.join(T.OUT, e["file"])
        if e["n_rows"] > XLSX_MAX_ROWS:
            ws.append([f"{e['id']}: {e['title']}"])
            ws.append([f"Too large for the workbook ({e['n_rows']:,} rows). Full table: {e['file']}"])
            continue
        if not os.path.exists(path):
            ws.append([f"{e['id']}: CSV not found ({e['file']})"])
            continue
        d = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        # 數字欄轉回數值(只轉整欄皆可轉者;'<10' 等字串保持文字)
        conv = {}
        for c in d.columns:
            s = d[c]
            nonempty = s[s != ""]
            num = pd.to_numeric(nonempty, errors="coerce")
            conv[c] = bool(len(nonempty)) and num.notna().all()
        widths = []
        for i, c in enumerate(d.columns, start=1):
            sample = d[c].head(200).astype(str).str.len()
            w = min(max(len(str(c)) * 0.9, (sample.max() if len(sample) else 8) * 1.05, 8), 60)
            widths.append(w)
            ws.column_dimensions[get_column_letter(i)].width = w
        cells = []
        for c in d.columns:
            cell = WriteOnlyCell(ws, value=c)
            cell.font = bold
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cells.append(cell)
        ws.append(cells)
        cols = list(d.columns)
        for row in d.itertuples(index=False, name=None):
            out = []
            for c, v in zip(cols, row):
                if v == "":
                    out.append(None)
                elif conv[c]:
                    f = float(v)
                    out.append(int(f) if f.is_integer() and abs(f) < 1e15 and "." not in v and "e" not in v.lower() else f)
                else:
                    out.append(v)
            ws.append(out)
        if e.get("note"):
            ws.append([])
            ws.append([f"Note: {e['note']}"])
        del d
    wb.save(XLSX)
    return XLSX
