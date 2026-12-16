#!/usr/bin/env python3
"""主分析入口:一個「性狀 × PRS」的點估計、bootstrap(9.2)、異質性檢定與同步區間(9.1)。

用法:
  run_main.py --trait <t> --score <pgs_id> [--synthetic] [--nboot N] [--workers K] [--diag-random4 R]

輸出(彙總層級;--synthetic 時檔名加 SYNTH_ 並放 03_中間結果/analysis_dev/):
  <trait>__<score>__estimates.csv      點估計與 95% 百分位 CI(全體與每個子群,每個指標),含狀態/原因
  <trait>__<score>__heterogeneity.csv  Wald 異質性檢定、相對全距 RR 與 CI
  <trait>__<score>__simultaneous.csv   面向內同步 95% 區間(成對差值、各子群值、E1/E3 成對相對差值)
  <trait>__<score>__deciles.csv        預測值/風險十分位的觀察對預期
  <trait>__<score>__meta.json          執行資訊(樣本數、時間、種子、凍結表核對、去掉的共變項等)
  [--diag-random4] <trait>__<score>__diag_random4.csv  隨機四組診斷的拒絕率
個人層級(只寫到 ~/twb_work/derived/prs_calib/analysis[_dev]/):
  <trait>__<score>__oof.parquet        折外預測(geno_id、折別、預測值)
  <trait>__<score>__boot.npz           bootstrap 重抽值(重抽 × 子群 × 指標;彙總層級,供 9.5 與 8.4)
"""
import os
import sys
import time
import json
import argparse
import resource

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import an_lib as L  # noqa: E402
import infer as I  # noqa: E402
import report as RP  # noqa: E402
from engine import Engine, MQ, MB  # noqa: E402

FROZEN = os.path.join(L.C.MID, "step0_frozen", "frozen_counts.csv")


def frozen_check(eng, trait):
    """把引擎依 4.4 判定的可分析與否、人數,與凍結表(資料角色 all)逐格核對。"""
    if not os.path.exists(FROZEN):
        return dict(checked=False, reason="找不到凍結表")
    f = pd.read_csv(FROZEN, dtype=str)
    f = f[(f.trait == trait) & (f["資料角色"] == "all")]
    mism = []
    for g in eng.groups:
        r = f[(f["面向"] == g["facet"]) & (f["子群"] == g["level"])]
        if len(r) != 1:
            mism.append(f"{g['facet']}/{g['level']}:凍結表無此列")
            continue
        r = r.iloc[0]
        an_f = r["判定"] == "可分析"
        if an_f != g["analyzable"]:
            mism.append(f"{g['facet']}/{g['level']}:可分析判定不一致")
        for col, key in (("可判定人數", "n"), ("病例數", "cases"), ("對照數", "controls")):
            v = r.get(col)
            if key in g and isinstance(v, str) and v not in ("<10", ""):
                if int(float(v)) != g[key]:
                    mism.append(f"{g['facet']}/{g['level']}:{col} 不一致")
    return dict(checked=True, n_groups=len(eng.groups), mismatches=mism)


def frozen_counts(trait):
    """凍結表(資料角色 all)已公開的人數字串,供遮蔽取較保守者。"""
    if not os.path.exists(FROZEN):
        return {}
    f = pd.read_csv(FROZEN, dtype=str, keep_default_na=False)
    f = f[(f.trait == trait) & (f["資料角色"] == "all")]
    return {(r["面向"], r["子群"]): {"n": r["可判定人數"], "cases": r["病例數"], "controls": r["對照數"]} for _, r in f.iterrows()}


def _boot_worker(args):
    b0, b1 = args
    eng = _GLOBAL["eng"]
    th, dc, dg = [], [], []
    for b in range(b0, b1):
        wf = _GLOBAL.get("wfun")
        w = wf(b) if wf is not None else L.boot_weights(eng.n, b)[0]
        r = eng.compute(w)
        th.append(r["theta"])
        dc.append(r["dec"])
        if _GLOBAL.get("diag"):
            dg.append(eng.compute_diag(w, r["inter"]))
    return np.stack(th), np.stack(dc), (np.stack(dg) if dg else None)


_GLOBAL = {}


def run_bootstrap(eng, nboot, workers=1, diag=False, log=None, wfun=None):
    """wfun(b) → 權重;None = 以個人為單位重抽(an_lib.boot_weights)。10.6(i) 用群集重抽。"""
    _GLOBAL["eng"] = eng
    _GLOBAL["diag"] = diag
    _GLOBAL["wfun"] = wfun
    chunk = 10
    tasks = [(b, min(b + chunk, nboot)) for b in range(0, nboot, chunk)]
    th, dc, dg = [], [], []
    t0 = time.time()
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            for i, (a, b_, c) in enumerate(pool.imap(_boot_worker, tasks)):
                th.append(a); dc.append(b_); dg.append(c)
                if log and (i + 1) % 10 == 0:
                    log(f"  bootstrap {min((i + 1) * chunk, nboot)}/{nboot}({time.time() - t0:.0f}s)")
    else:
        for i, t in enumerate(tasks):
            a, b_, c = _boot_worker(t)
            th.append(a); dc.append(b_); dg.append(c)
            if log and (i + 1) % 10 == 0:
                log(f"  bootstrap {t[1]}/{nboot}({time.time() - t0:.0f}s)")
    return np.concatenate(th), np.concatenate(dc), (np.concatenate(dg) if diag else None)


def diag_table(eng, diag_point, diag_reps, head):
    """隨機四組診斷:每個分割做同一 Wald 檢定,回報名目 5% 下的拒絕率。"""
    names = L.CONFIRM_METRICS[eng.tt]
    rows = []
    R = diag_point.shape[0]
    for j, m in enumerate(names):
        ps, nt, nun = [], 0, 0
        for r in range(R):
            gs = np.flatnonzero(eng.diag_an[r] & np.isfinite(diag_point[r, :, j]))
            if len(gs) < 2:
                continue
            wt = I.wald_test(diag_point[r, gs, j], diag_reps[:, r, gs, j])
            nt += 1
            if wt["status"].startswith("無法"):
                nun += 1
            ps.append(wt["p"])
        ps = np.array(ps)
        rej = float(np.mean(ps < 0.05)) if len(ps) else np.nan
        rows.append(dict(**head, metric=m, n_partitions=R, n_tested=nt, n_untestable=nun, reject_rate_5pct=rej,
                         flag_liberal=bool(rej > 0.075) if np.isfinite(rej) else None))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trait", required=True)
    ap.add_argument("--score", required=True)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--nboot", type=int, default=L.C.N_BOOT)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--diag-random4", type=int, default=0, help="隨機四組診斷的分割數(計畫:200;0 = 不做)")
    ap.add_argument("--tag", default="", help="檔名附加標記(測試用)")
    a = ap.parse_args(argv)

    t_start = time.time()
    log = lambda *s: print(f"[run_main {a.trait}×{a.score}]", *s, flush=True)  # noqa: E731
    sel = L.selected_scores()
    row = sel[(sel.pgs_id == a.score) & (sel.trait_key == a.trait)]
    if len(row) != 1:
        raise SystemExit(f"{a.score} 不是性狀 {a.trait} 的入選分數")
    row = row.iloc[0]
    tt = L.trait_type(a.trait)
    mid, der = L.out_dirs(a.synthetic)
    prefix = (L.SYNTH_PREFIX if a.synthetic else "") + f"{a.trait}__{a.score}{a.tag}"

    base = L.read_base([a.trait])
    score = L.load_score(a.score, synthetic=a.synthetic)
    prs_z, mu, sd = L.standardize_prs(score, base.geno_id.values)
    prs_z = prs_z.reindex(base.geno_id.values).values
    d = L.build_trait_data(base, base[a.trait].astype(float).values, prs_z, trait=a.trait, ttype=tt)
    log(f"分析樣本 n = {d['n']:,}(分析母群 {d['n_pop']:,})")
    t0 = time.time()
    eng = Engine(d)
    pt = eng.compute(np.ones(d["n"]), point=True)
    t_point = time.time() - t0
    fz = frozen_check(eng, a.trait)
    log(f"點估計 {t_point:.1f}s;凍結表核對:{len(fz.get('mismatches', []))} 處不一致")
    if a.diag_random4:
        eng.setup_diag(a.diag_random4, L.C.SEED)
        diag_point = eng.compute_diag(np.ones(d["n"]), pt["inter"])
    t0 = time.time()
    reps, dreps, diag_reps = run_bootstrap(eng, a.nboot, a.workers, diag=bool(a.diag_random4), log=log)
    t_boot = time.time() - t0
    log(f"bootstrap {a.nboot} 次 {t_boot:.1f}s")

    info = dict(trait=a.trait, trait_zh=L.TRAIT_ZH[a.trait], score=a.score, category=row.category,
                synthetic=a.synthetic, dec_bin=pt["dec_bin"], frozen_counts=frozen_counts(a.trait))
    est, het, sim, dec = RP.build_tables(eng, pt["theta"], reps, pt["dec"], dreps, info)
    paths = {}
    for nm, df_ in (("estimates", est), ("heterogeneity", het), ("simultaneous", sim), ("deciles", dec)):
        bad = RP.scan_mask(df_)
        if bad:
            raise RuntimeError(f"遮蔽掃描失敗:{nm} 有 {bad} 格 <10 未遮蔽")
        p = os.path.join(mid, f"{prefix}__{nm}.csv")
        df_.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")
        paths[nm] = p
    if a.diag_random4:
        head = dict(trait=a.trait, ttype=tt, score=a.score, synthetic=a.synthetic)
        dg = diag_table(eng, diag_point, diag_reps, head)
        p = os.path.join(mid, f"{prefix}__diag_random4.csv")
        dg.to_csv(p, index=False, encoding="utf-8", lineterminator="\n")
        paths["diag_random4"] = p
    # 個人層級:折外預測;彙總層級:bootstrap 重抽值 → DERIVED
    oof = pd.DataFrame({"geno_id": d["geno_id"], "fold": d["fold"] + 1, **pt["oof"]})
    oof.to_parquet(os.path.join(der, f"{prefix}__oof.parquet"), index=False)
    names = MQ if tt == "quant" else MB
    np.savez_compressed(os.path.join(der, f"{prefix}__boot.npz"), theta=reps, point=pt["theta"], dec=dreps,
                        dec_point=pt["dec"], metrics=np.array(names),
                        facets=np.array([g["facet"] for g in eng.groups]), subgroups=np.array([g["level"] for g in eng.groups]),
                        seed=L.C.SEED, nboot=a.nboot, n=d["n"])
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    import hashlib
    sample_hash = hashlib.sha256("\n".join(d["geno_id"]).encode()).hexdigest()
    meta = dict(trait=a.trait, score=a.score, category=row.category, synthetic=a.synthetic, ttype=tt, n=d["n"],
                sample_sha256=sample_hash, boot_rng="numpy default_rng([SEED, b]).integers(0, n, n),b = 0..nboot−1,樣本依 geno_id 排序",
                n_pop=d["n_pop"], nboot=a.nboot, seed=L.C.SEED, prs_raw_mean_sd_in_pop=[mu, sd],
                m0_full_z_prs=eng.plan["m0_full"]["z_prs"], weak_prs=eng.plan["weak_prs"],
                dropped_cols={f"{g['facet']}/{g['level']}": c for g, c in zip(eng.groups, eng.plan["dropped_cols"]) if c},
                frozen_check=fz, t_point_s=round(t_point, 1), t_boot_s=round(t_boot, 1),
                t_total_s=round(time.time() - t_start, 1), max_rss_mb=round(mem, 1), workers=a.workers,
                cpu_user_s=round(resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime, 1),
                load_avg_at_end=os.getloadavg(), score_source=dict(L.LAST_SCORE_SOURCE) if not a.synthetic else "合成",
                prs_missing_in_pop=int(score.reindex(base.geno_id.values).isna().sum()),
                versions=dict(numpy=np.__version__, pandas=pd.__version__), outputs=paths)
    if tt == "binary":
        meta["m0_point_status"] = eng.plan["point_status"]["m0_status"]
    L.write_json(os.path.join(mid, f"{prefix}__meta.json"), meta)
    log(f"完成 {time.time() - t_start:.1f}s,最大記憶體 {mem:.0f} MB")
    return meta


if __name__ == "__main__":
    main()
