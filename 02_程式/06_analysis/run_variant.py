#!/usr/bin/env python3
"""第 10 節敏感度分析的入口:一個「變體 × 性狀 × 分數」。

用法:run_variant.py --variant <名稱> --trait <t> --score <PGS> [--nboot 200] [--synthetic]
  變體名稱見 variants.VARIANTS。約定(計畫第 12 節):重算全部指標的點估計,95% CI 用同一重抽序列
  (default_rng([SEED, b]),b = 0..199)的前 200 次;不做確認性檢定、不進 Holm 族。
輸出:03_中間結果/sensitivity/<variant>/<trait>__<score>__estimates.csv、__meta.json(彙總;合成加 SYNTH_)
      ~/twb_work/derived/prs_calib/sensitivity/<variant>/<trait>__<score>__boot.npz(重抽值,供兩組差的 CI)
不適用的組合寫一份只有狀態的 meta.json(status = 不適用,含原因)。
"""
import os
import sys
import time
import argparse
import resource

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import an_lib as L  # noqa: E402
import report as RP  # noqa: E402
import variants as V  # noqa: E402
import run_main as RM  # noqa: E402
from engine import Engine, MQ, MB  # noqa: E402

SENS_MID = os.path.join(L.C.MID, "sensitivity")
SENS_DER = os.path.join(L.C.DERIVED, "sensitivity")


def out_paths(variant, trait, score, synthetic):
    mid = os.path.join(SENS_MID, variant)
    der = os.path.join(SENS_DER, variant)
    os.makedirs(mid, exist_ok=True)
    os.makedirs(der, exist_ok=True)
    pre = (L.SYNTH_PREFIX if synthetic else "") + f"{trait}__{score}"
    return mid, der, pre


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(V.VARIANTS))
    ap.add_argument("--trait", required=True)
    ap.add_argument("--score", required=True)
    ap.add_argument("--nboot", type=int, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    t0 = time.time()
    v = V.VARIANTS[a.variant]
    nboot = a.nboot or v.get("nboot", 200)
    log = lambda *s: print(f"[variant {a.variant} {a.trait}×{a.score}]", *s, flush=True)  # noqa: E731
    mid, der, pre = out_paths(a.variant, a.trait, a.score, a.synthetic)
    ok, why = V.applicable(a.variant, a.trait, a.score)
    if not ok:
        L.write_json(os.path.join(mid, f"{pre}__meta.json"), dict(variant=a.variant, trait=a.trait, score=a.score,
                                                                   status="不適用", reason=why))
        log("不適用:", why)
        return
    d, info, wfun = V.build(a.variant, a.trait, a.score, synthetic=a.synthetic)
    log(f"n = {d['n']:,}")
    eng = Engine(d)
    pt = eng.compute(np.ones(d["n"]), point=True)
    reps, dreps, _ = RM.run_bootstrap(eng, nboot, a.workers, wfun=wfun, log=log)
    sel = L.selected_scores()
    cat = sel[sel.pgs_id == a.score].category.iloc[0]
    tinfo = dict(trait=a.trait, trait_zh=L.TRAIT_ZH[a.trait], score=a.score, category=cat,
                 synthetic=a.synthetic, dec_bin=pt["dec_bin"])
    est, het, sim, dec = RP.build_tables(eng, pt["theta"], reps, pt["dec"], dreps, tinfo)
    est.insert(0, "variant", a.variant)
    if info.get("kin_fallback"):
        keep = est.metric.isin(["inc_r2", "auc"])
        est.loc[~keep, ["estimate", "ci_lo", "ci_hi", "boot_mean_minus_est"]] = np.nan
        est.loc[~keep & (est.status == "可分析"), "status"] = "未報告(親屬配對涵蓋不足,依 10.6(i) 只報 E1、E3)"
        est.loc[keep, "reason"] = "CI 未處理親緣(以個人為單位重抽)"
    if RP.scan_mask(est):
        raise RuntimeError("遮蔽掃描失敗")
    est.to_csv(os.path.join(mid, f"{pre}__estimates.csv"), index=False, encoding="utf-8", lineterminator="\n")
    names = MQ if eng.tt == "quant" else MB
    np.savez_compressed(os.path.join(der, f"{pre}__boot.npz"), theta=reps, point=pt["theta"], metrics=np.array(names),
                        facets=np.array([g["facet"] for g in eng.groups]),
                        subgroups=np.array([g["level"] for g in eng.groups]), nboot=nboot, n=d["n"])
    import hashlib
    info.update(status="完成", trait=a.trait, score=a.score, nboot=nboot, seed=L.C.SEED,
                sample_sha256=hashlib.sha256("\n".join(d["geno_id"]).encode()).hexdigest(),
                cov_dropped_global=eng.plan["cov_dropped_global"], weak_prs=eng.plan["weak_prs"],
                m0_full_z_prs=eng.plan["m0_full"]["z_prs"], t_total_s=round(time.time() - t0, 1),
                max_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
    L.write_json(os.path.join(mid, f"{pre}__meta.json"), info)
    log(f"完成 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
