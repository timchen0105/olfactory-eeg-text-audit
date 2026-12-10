"""
Camera-ready analysis r12 — per-participant null spread for the Int-B forest plots
================================================================================
`r8_participants.py` recomputed each Int-B participant's Table-2 composite
(`intensity|all|zs_detrend`, in-fold, 200-draw null) with `fqw2m_multitarget.run_subject`, but
stored only the MEAN of the null. The forest plots need each participant's null spread.

This script replays `fqw2m_multitarget.run_subject` for the zs_detrend regime exactly (same
loader, same trial filter, same stable per-participant seed, same order of permutations), so the
real composite and the null mean reproduce r8 exactly, and it additionally keeps the SD and the
2.5/97.5 percentiles of the 200 null draws.

Nothing in fqw2m_multitarget or r8 is modified; they are only imported.
"""
import os, sys, json, hashlib, warnings, numpy as np
warnings.filterwarnings('ignore')
os.environ['NNULL'] = os.environ.get('NNULL', '200')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from joblib import Parallel, delayed
import fqw2m_multitarget as FQ
from fqw2m_loader import list_subjects, load_subject

REGIME = 'zs_detrend'
KEY = 'intensity|all'


def run_subject(sd, E, axes, Erand, axrand, seed=0):
    """fqw2m_multitarget.run_subject with REGIMES = ['zs_detrend'], keeping the null draws."""
    name = os.path.basename(sd)
    try:
        d = load_subject(sd)
    except Exception:
        return name, None
    F = d['F']; mag = F.mean(1)
    R = {k: d[k].astype(float) for k in FQ.DIMS}
    keep = np.isfinite(F).all(1) & np.isfinite(mag) & np.isfinite(d['acq'])
    for v in R.values():
        keep &= np.isfinite(v)
    F, mag, acq, odor = F[keep], mag[keep], d['acq'][keep], d['odor'][keep]
    R = {k: v[keep] for k, v in R.items()}
    if len(odor) < 40 or len(np.unique(odor)) < 4 or min(np.std(v) for v in R.values()) < 1e-9:
        return name, None
    o = np.argsort(acq)
    F, mag, acq, odor = F[o], mag[o], acq[o], odor[o]
    R = {k: v[o] for k, v in R.items()}
    stable = int(hashlib.md5(name.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(stable % 10000 + seed)
    # Replay the random stream of the run behind Table 2 and r8. r8 set FQ.REGIMES =
    # ['zs_detrend'] in the parent process only; its joblib (loky) workers re-imported
    # fqw2m_multitarget with the default REGIMES = ['cv', 'detrend', 'zs', 'zs_detrend'], so each
    # participant's generator first drew the cv, detrend and zs nulls. Its p-values equal the
    # 200-draw Table-2 logs exactly (Int-B2 .0002, Int-B1 .0840), which confirms this.
    for reg in ('cv', 'detrend', 'zs'):
        if FQ.run_regime(F, mag, R, odor, acq, reg, E, axes, Erand, axrand) is None:
            continue
        for _ in range(FQ.NNULL):
            {k: rng.permutation(v) for k, v in R.items()}
    real = FQ.run_regime(F, mag, R, odor, acq, REGIME, E, axes, Erand, axrand)
    if real is None:
        return name, None
    nulls = []
    for _ in range(FQ.NNULL):
        Rp = {k: rng.permutation(v) for k, v in R.items()}
        x = FQ.run_regime(F, mag, Rp, odor, acq, REGIME, E, axes, Erand, axrand)
        if x:
            nulls.append(x)
    vals = np.array([x.get(KEY, np.nan) for x in nulls], float)
    try:
        ntr = int(np.isfinite(load_subject(sd)['intensity']).sum())
    except Exception:
        ntr = -1
    return name, dict(comp=float(real[KEY]), null=float(np.nanmean(vals)),
                      null_sd=float(np.nanstd(vals, ddof=1)),
                      null_q025=float(np.nanpercentile(vals, 2.5)),
                      null_q975=float(np.nanpercentile(vals, 97.5)), ntrials=ntr)


def main():
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E = {d: enc.encode(FQ.LADDERS[d], normalize_embeddings=True).astype(np.float64) for d in FQ.DIMS}
    axes = {d: (E[d][-1] - E[d][0]) / np.linalg.norm(E[d][-1] - E[d][0]) for d in FQ.DIMS}
    rg = np.random.default_rng(5); Erand, axrand = [], []
    for _ in range(FQ.NRAND):
        Er = rg.standard_normal((FQ.NRUNG, 384)); Er /= np.linalg.norm(Er, axis=1, keepdims=True)
        Erand.append(Er); axrand.append((Er[-1] - Er[0]) / np.linalg.norm(Er[-1] - Er[0]))
    r8 = json.load(open(os.path.join(OUT, 'r8_participants.json')))['intb_rows']
    print(f"[r12: Int-B per-participant null spread] {REGIME} composite | NNULL = {FQ.NNULL}\n", flush=True)
    res = {}
    for exp, lab in ((2, 'Int-B2'), (1, 'Int-B1')):
        subs = list_subjects(exp)
        R = Parallel(n_jobs=18)(delayed(run_subject)(sd, E, axes, Erand, axrand) for sd in subs)
        rows = [dict(id=n, **o) for n, o in R if o]
        old = {r['id']: r for r in r8[lab]}
        worst = max(max(abs(r['comp'] - old[r['id']]['comp']), abs(r['null'] - old[r['id']]['null']))
                    for r in rows)
        same_ids = sorted(r['id'] for r in rows) == sorted(old)
        sds = np.array([r['null_sd'] for r in rows])
        print(f"  {lab}: n = {len(rows)}  same participants as r8: {same_ids}  "
              f"max |diff| vs r8 (composite, null mean) = {worst:.2e} "
              f"({'IDENTICAL' if worst < 1e-12 and same_ids else 'MISMATCH'})")
        print(f"          null SD per participant: median {np.median(sds):.4f}, "
              f"range [{sds.min():.4f}, {sds.max():.4f}]", flush=True)
        res[lab] = dict(rows=rows, reproduction_max_abs_diff_vs_r8=worst, same_ids=same_ids)
    json.dump(res, open(os.path.join(OUT, 'r12_intb_null_spread.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r12_intb_null_spread.json")


if __name__ == '__main__':
    main()
