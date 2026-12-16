#!/usr/bin/env python3
"""彙總輸出(遮蔽 <10)與參數表。"""
import numpy as np
import pandas as pd
from rc_common import mask_n, MIN_CELL
from p0_lib import suppress

R1_KEYS = ("b_", "g_")


COMPLETE_FACETS = {"性別", "年齡層", "PC1 四分位"}     # 分析母群中不會缺失:未歸入者為結構性 0,不需保護


def _facet_hidden(cells, total, complete=False):
    """cells: [(子群, 值)];total: 全體值。以 p0_lib.suppress 做次級遮蔽:
    關係式「全體 = Σ 子群 + 未歸入此面向者(如教育缺失)」;未歸入者為不公開的輔助格,<10(含 0)視為需保護。
    回傳 {子群: 是否遮蔽}。"""
    vals = np.array([total] + [v for _, v in cells] + [total - sum(v for _, v in cells)], dtype=np.int64)
    k = len(cells)
    published = np.r_[True, np.ones(k, bool), False]
    if complete and vals[-1] != 0:
        raise ValueError("完整分割的面向人數加總不等於全體")
    sens_aux = np.r_[False, np.zeros(k, bool), (not complete) and vals[-1] < MIN_CELL]
    rel = [np.arange(k + 2)]
    hid = suppress(vals, published, sens_aux, rel)
    return {c: bool(h) for (c, _), h in zip(cells, hid[1:k + 1])}, bool(hid[0])


def mask_subgroup(sub, kind):
    """人數遮蔽(<10)與次級遮蔽(同一面向內差分保護;與 step0 凍結表相同的 p0_lib.suppress 規則)。
    n、病例數、對照數各自做;病例數只有在病例與對照都未遮蔽時才顯示(否則 n − 病例數 可反推對照)。
    主要遮蔽(n、病例或對照 <10)的格子,指標一併留空;只因次級遮蔽而隱藏人數的格子保留指標(比例不洩漏人數)。
    遮蔽的格子沿用專案慣例顯示為 "<10"。"""
    s = sub.copy()
    key = s[["面向", "子群", "n"] + (["病例數"] if kind == "binary" else [])].drop_duplicates(["面向", "子群"])
    tot = key[key["面向"] == "全體"].iloc[0]
    hid_n, hid_c = {}, {}
    for facet, g in key[key["面向"] != "全體"].groupby("面向", sort=False):
        cp = facet in COMPLETE_FACETS
        h, _ = _facet_hidden(list(zip(g["子群"], g["n"].astype(int))), int(tot["n"]), cp)
        hid_n.update({(facet, c): v for c, v in h.items()})
        if kind == "binary":
            ca = g["病例數"].astype(int).values
            ct = g["n"].astype(int).values - ca
            h1, _ = _facet_hidden(list(zip(g["子群"], ca)), int(tot["病例數"]), cp)
            h2, _ = _facet_hidden(list(zip(g["子群"], ct)), int(tot["n"]) - int(tot["病例數"]), cp)
            hid_c.update({(facet, c): (h1[c] or h2[c]) for c in g["子群"]})
    n = s.n.values
    kk = list(zip(s["面向"], s["子群"]))
    if kind == "binary":
        ca = s["病例數"].astype(float).values
        ct = n - ca
        small = (n < MIN_CELL) | (ca < MIN_CELL) | (ct < MIN_CELL)
        tot_small = (int(tot["病例數"]) < MIN_CELL) or (int(tot["n"]) - int(tot["病例數"]) < MIN_CELL)
        s["病例數"] = [("<10" if (c < MIN_CELL or k < MIN_CELL or hid_c.get(q, False) or (q[0] == "全體" and tot_small)) else int(c))
                    for c, k, q in zip(ca, ct, kk)]
    else:
        small = n < MIN_CELL
        s = s.drop(columns="病例數")
    for c in ("估計值", "CI下界", "CI上界"):
        s[c] = s[c].astype(object).where(~small, "")
    s["n"] = [("<10" if (v < MIN_CELL or hid_n.get(q, False)) else int(v)) for v, q in zip(n, kk)]
    return s


def params_rows(fold_label, params, kind):
    """把 fit_apply 的參數整理成長表。"""
    rows = []
    m0 = params["M0"]
    rows.append(dict(擬合=fold_label, 模型="M0", 參數="PRS 係數", 估計值=m0["beta"][-1], 標準誤=np.nan, 收斂=True))
    if kind == "quant":
        rows.append(dict(擬合=fold_label, 模型="M0", 參數="殘差標準差", 估計值=m0["sigma"], 標準誤=np.nan, 收斂=True))
    for s_, p in sorted(params["B1"].items()):
        if p is None:
            rows.append(dict(擬合=fold_label, 模型="B1", 參數=f"{s_}:沿用 B0", 估計值=np.nan, 標準誤=np.nan, 收斂=False))
            continue
        rows.append(dict(擬合=fold_label, 模型="B1", 參數=f"{s_}:a", 估計值=p["a"], 標準誤=p.get("se_a", np.nan), 收斂=True))
        rows.append(dict(擬合=fold_label, 模型="B1", 參數=f"{s_}:b", 估計值=p["b"], 標準誤=p.get("se_b", np.nan), 收斂=True))
        if kind == "quant":
            rows.append(dict(擬合=fold_label, 模型="B1", 參數=f"{s_}:sigma", 估計值=p["sigma"], 標準誤=np.nan, 收斂=True))
    for mdl in ("B2", "R1"):
        p = params[mdl]
        for nm, e, se in zip(p["names"], p["est"], p["se"]):
            rows.append(dict(擬合=fold_label, 模型=mdl, 參數=nm, 估計值=e, 標準誤=se, 收斂=p["converged"],
                             迭代次數=p["n_iter"], 未收斂原因=p["reason"]))
    if "R2" in params:
        rows.append(dict(擬合=fold_label, 模型="R2", 參數="CQR q", 估計值=params["R2"]["q"], 標準誤=np.nan, 收斂=True,
                         備註=f"校正集 {mask_n(params['R2']['n_cal'])} 人;k = {params['R2']['k']};訓練 {mask_n(params['R2']['n_train'])} 人"))
    c = params["context"]
    for k in ("age", "PC1", "PC2"):
        rows.append(dict(擬合=fold_label, 模型="情境向量", 參數=f"{k} 中心", 估計值=c["center"][k], 標準誤=np.nan, 收斂=True))
        rows.append(dict(擬合=fold_label, 模型="情境向量", 參數=f"{k} 尺度", 估計值=c["scale"][k], 標準誤=np.nan, 收斂=True))
    rows.append(dict(擬合=fold_label, 模型="情境向量", 參數="教育眾數組/參考組", 估計值=np.nan, 標準誤=np.nan, 收斂=True,
                     備註=f"{c['edu_mode']}/{c['edu_ref']};移除:{','.join(c['dropped']) or '無'}"))
    return rows


def report_rows(res, kind):
    rows = []
    for mdl in ("B2", "B2_centered", "R1"):
        f = res[mdl]
        nm, est, se = f.params()
        lab = "全體(以 8.1 的 M0 折外預測擬合;報告用)"
        note = ""
        if mdl == "B2_centered":
            lab = "全體(報告用;預測值與 d 以擬合樣本平均中心化,只供解讀)"
            note = f"中心:預測值 {f.centers[0]:.6g};d {f.centers[1]:.6g}"
        for a, b, c in zip(nm, est, se):
            rows.append(dict(擬合=lab, 模型=mdl, 參數=a, 估計值=b, 標準誤=c,
                             收斂=f.converged, 迭代次數=f.f["n_iter"], 未收斂原因=f.reason, 備註=note))
    for s_, p in sorted(res["B1"].par.items()):
        if p is None:
            continue
        rows.append(dict(擬合="全體(報告用)", 模型="B1", 參數=f"{s_}:b", 估計值=p["b"], 標準誤=p.get("se_b", np.nan), 收斂=True))
    return rows


def notes_df(notes):
    return pd.DataFrame(notes, columns=["位置", "模型", "層或折", "註記"])
