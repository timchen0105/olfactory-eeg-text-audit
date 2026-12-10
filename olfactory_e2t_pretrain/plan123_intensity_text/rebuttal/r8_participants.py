"""
Camera-ready analysis E/F — participant-level distributions, CIs, and Int-B1 vs Int-B2.
====================================================================================
Participant-level effect distributions and confidence intervals, and formal evidence on the
Int-B1 non-replication versus Int-B2.

Int-A: per-participant composite (zs_detrend, in-fold) from r1_concentration.json (exact Table-2
estimator, 200-draw nulls). Int-B1/Int-B2: per-participant `intensity|all|zs_detrend` recomputed
with the exact function that produced Table 2's Int-B rows (fqw2m_multitarget.run_subject,
in-fold detrending, NNULL=200, its own seeds), restricted to the zs_detrend regime.
Effect per participant = composite minus that participant's matched-null mean.
"""
import os, sys, json, warnings, numpy as np
warnings.filterwarnings('ignore')
os.environ['NNULL'] = os.environ.get('NNULL', '200')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from scipy.stats import ttest_ind, ttest_rel, ttest_1samp, wilcoxon
from joblib import Parallel, delayed
import fqw2m_multitarget as FQ
from fqw2m_loader import list_subjects, load_subject
FQ.REGIMES = ['zs_detrend']                       # only the cell Table 2 reports


def intb(exp):
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E = {d: enc.encode(FQ.LADDERS[d], normalize_embeddings=True).astype(np.float64) for d in FQ.DIMS}
    axes = {d: (E[d][-1] - E[d][0]) / np.linalg.norm(E[d][-1] - E[d][0]) for d in FQ.DIMS}
    rg = np.random.default_rng(5); Erand, axrand = [], []
    for _ in range(FQ.NRAND):
        Er = rg.standard_normal((FQ.NRUNG, 384)); Er /= np.linalg.norm(Er, axis=1, keepdims=True)
        Erand.append(Er); axrand.append((Er[-1] - Er[0]) / np.linalg.norm(Er[-1] - Er[0]))
    subs = list_subjects(exp)
    R = Parallel(n_jobs=18)(delayed(FQ.run_subject)(sd, E, axes, Erand, axrand) for sd in subs)
    rows = []
    for (name, out), sd in zip(R, subs):
        if not out or 'intensity|all|zs_detrend' not in out:
            continue
        try:
            ntr = int(np.isfinite(load_subject(sd)['intensity']).sum())
        except Exception:
            ntr = -1
        rows.append(dict(id=name, comp=out['intensity|all|zs_detrend'],
                         null=out['NULL|intensity|all|zs_detrend'], ntrials=ntr))
    return rows


def describe(label, comp, null, rng):
    eff = comp - null
    boot = np.array([rng.choice(eff, len(eff)).mean() for _ in range(10000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    q = np.percentile(comp, [10, 25, 50, 75, 90])
    d = dict(n=len(comp), mean=float(comp.mean()), null_mean=float(null.mean()),
             effect=float(eff.mean()), ci95=[float(lo), float(hi)],
             p_t=float(ttest_rel(comp, null).pvalue), p_wilcoxon=float(wilcoxon(eff).pvalue),
             n_above_own_null=int((eff > 0).sum()), pct=[float(x) for x in q],
             sd=float(comp.std(ddof=1)))
    print(f"  {label:7s} n={d['n']:>2d}  composite {d['mean']:+.4f} (null {d['null_mean']:+.4f})  "
          f"effect {d['effect']:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p_t={d['p_t']:.4f}  p_W={d['p_wilcoxon']:.4f}  "
          f"above own null {d['n_above_own_null']}/{d['n']}")
    print(f"          per-participant composite percentiles 10/25/50/75/90 = "
          + " / ".join(f"{x:+.3f}" for x in q) + f"   sd={d['sd']:.3f}")
    return d


def main():
    rng = np.random.default_rng(7)
    A = json.load(open(os.path.join(OUT, 'r1_concentration.json')))['per_subject']
    a_comp = np.array([v['pD_both|zs_detrend'] for v in A.values()])
    a_null = np.array([v['NULLx|pD_both|zs_detrend'] for v in A.values()])
    print("[Rebuttal E/F: participant-level] zs_detrend composite, effect = composite - own null mean\n", flush=True)
    B = {}
    for exp, lab in ((2, 'Int-B2'), (1, 'Int-B1')):
        rows = intb(exp)
        B[lab] = rows
        print(f"  [{lab}] reproduction: mean composite over {len(rows)} participants = "
              f"{np.mean([r['comp'] for r in rows]):+.4f}  (Table 2: {'+0.060' if exp == 2 else '+0.052'}); "
              f"median rated trials/participant = {int(np.median([r['ntrials'] for r in rows]))}", flush=True)
    print()
    S = {'Int-A': describe('Int-A', a_comp, a_null, rng)}
    arms = {'Int-A': a_comp - a_null}
    for lab in ('Int-B2', 'Int-B1'):
        c = np.array([r['comp'] for r in B[lab]]); n = np.array([r['null'] for r in B[lab]])
        S[lab] = describe(lab, c, n, rng); arms[lab] = c - n
    print("\n  between-arm differences in mean effect (Welch t; permutation p, 10,000 draws):")
    out_cmp = {}
    for x, y in (('Int-B1', 'Int-B2'), ('Int-B1', 'Int-A'), ('Int-B2', 'Int-A')):
        u, v = arms[x], arms[y]
        pw = ttest_ind(u, v, equal_var=False).pvalue
        allv = np.concatenate([u, v]); obs = u.mean() - v.mean(); cnt = 0
        for _ in range(10000):
            pr = rng.permutation(allv); cnt += abs(pr[:len(u)].mean() - pr[len(u):].mean()) >= abs(obs)
        pp = (cnt + 1) / 10001
        out_cmp[f'{x} vs {y}'] = dict(diff=float(obs), p_welch=float(pw), p_perm=float(pp))
        print(f"    {x} - {y}: {obs:+.4f}   Welch p = {pw:.3f}   permutation p = {pp:.3f}")
    pooled = np.concatenate([arms['Int-B1'], arms['Int-B2']])
    print(f"\n  Int-B1 + Int-B2 pooled (n={len(pooled)}): effect {pooled.mean():+.4f}, "
          f"t p = {ttest_1samp(pooled, 0).pvalue:.5f}, Wilcoxon p = {wilcoxon(pooled).pvalue:.5f}")
    json.dump(dict(summary=S, between=out_cmp, intb_rows=B,
                   pooled_B=dict(n=int(len(pooled)), effect=float(pooled.mean()),
                                 p_t=float(ttest_1samp(pooled, 0).pvalue), p_w=float(wilcoxon(pooled).pvalue))),
              open(os.path.join(OUT, 'r8_participants.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r8_participants.json")


if __name__ == '__main__':
    main()
