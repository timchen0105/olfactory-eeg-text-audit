"""
Camera-ready analysis C2 — Table 4 (temporal-resolution variants) rerun with in-fold detrending,
plus a regularisation sweep.
==========================================================================================
Two issues with the submitted Table 4:
  * Table 4 predates the in-fold correction (detrend fitted on all trials before the split);
  * ridge alpha=100 was chosen on Int-A at 24 features and reused at 48-144 features, so a
    higher-dimensional variant might lose only because it is under-regularised.

Estimator = the paper's Table-4 column: numeric ridge on the rating, zero-shot (leave one
odorant out, air in training), scored with Spearman WITHIN the held-out odorant, averaged over
the three held-out odorants, zs_detrend regime. Changes from t7hj2_timefreq_features.py: the
trend is fitted on the training split only; alpha in {1, 10, ..., 10^6} (ALPHAS); NNULL (default 200)
rating permutations at the paper's alpha=100. Features come from the original `build`.
"""
import os, sys, glob, json, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from t7hj2_timefreq_features import load_tv, build, CODEMAP, D
from scipy.stats import spearmanr, ttest_rel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed

NNULL = int(os.environ.get('NNULL', '200'))
ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0]
MODES = ['whole', 'post', 'post_T2', 'post_T3', 'post_T4', 'post_T6', 'erp6', 'pre']
LABEL = {'whole': 'whole-trial band power', 'post': 'post-stimulus only', 'post_T2': '2 time bins',
         'post_T3': '3 time bins', 'post_T4': '4 time bins', 'post_T6': '6 time bins',
         'erp6': 'ERP, 6 samples', 'pre': 'pre-stimulus only'}
PAPER = {'whole': 0.084, 'post': 0.083, 'post_T2': 0.084, 'post_T3': 0.080, 'post_T4': 0.055,
         'post_T6': 0.053, 'erp6': 0.026, 'pre': 0.007}


def zs_detrend_infold(F, r, od, idx, alphas):
    """-> array (len(alphas),): mean over held-out odorants of within-odorant Spearman."""
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    acc = [[] for _ in alphas]
    for H in (0, 1, 2):
        te = od == H
        tr = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)
        if te.sum() < 8 or tr.sum() < 20:
            continue
        M = np.column_stack([F, r])
        B = np.linalg.lstsq(Z[tr], M[tr], rcond=None)[0]
        R = M - Z @ B
        Fx, rx = R[:, :-1], R[:, -1]
        sc = StandardScaler().fit(Fx[tr])
        Xtr, Xte = sc.transform(Fx[tr]), sc.transform(Fx[te])
        for i, a in enumerate(alphas):
            p = Ridge(alpha=a).fit(Xtr, rx[tr]).predict(Xte)
            acc[i].append(spearmanr(p, rx[te]).correlation)
    if not acc[0] or len(acc[0]) < 2:
        return np.full(len(alphas), np.nan)
    return np.array([np.nanmean(a) for a in acc])


def run_subject(p):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    r = ti[:, 2].astype(float); idx = ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    base_ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0)
    if base_ok.sum() < 40 or len(set(od[base_ok & (od < 3)])) < 3:
        return sid, None
    rng = np.random.default_rng(3000 + sid)
    res = {}
    for mode in MODES:
        F = build(trials, fs, tvec, mode)
        ok = base_ok & np.isfinite(F).all(1)
        if ok.sum() < 40:
            continue
        o = np.argsort(idx[ok])
        Fm, rm, im, om = F[ok][o], r[ok][o], idx[ok][o], od[ok][o]
        real = zs_detrend_infold(Fm, rm, om, im, ALPHAS)
        nl = np.nanmean([zs_detrend_infold(Fm, rng.permutation(rm), om, im, [100.0])[0]
                         for _ in range(NNULL)])
        res[mode] = dict(real=[float(x) for x in real], null100=float(nl), dim=int(Fm.shape[1]))
    return sid, res


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[Rebuttal C2: Table 4 in-fold + alpha sweep] {len(subs)} files | modes={len(MODES)} | "
          f"alphas={ALPHAS} | {NNULL} nulls at alpha=100\n", flush=True)
    R = Parallel(n_jobs=18)(delayed(run_subject)(p) for p in subs)
    RES = {s: d for s, d in R if d}; SID = sorted(RES)
    print(f"  n = {len(SID)}\n")
    get = lambda m, i: np.array([RES[s][m]['real'][i] for s in SID if m in RES[s]], float)
    summary = {}

    ai = ALPHAS.index(100.0)
    print("  alpha = 100 (the paper's), zs_detrend, numeric read-out, within held-out odorant")
    print(f"  {'feature':24s}{'dim':>5s}{'rho':>9s}{'null':>9s}{'p null':>9s}{'p vs whole':>12s}{'paper(leaky)':>14s}")
    w = get('whole', ai)
    for m in MODES:
        v = get(m, ai); nl = np.array([RES[s][m]['null100'] for s in SID if m in RES[s]], float)
        k = np.isfinite(v) & np.isfinite(nl)
        pn = ttest_rel(v[k], nl[k]).pvalue
        pw = np.nan if m == 'whole' else ttest_rel(v, w).pvalue
        dim = RES[SID[0]][m]['dim']
        print(f"  {LABEL[m]:24s}{dim:>5d}{v.mean():>+9.4f}{nl[k].mean():>+9.4f}{pn:>9.4f}"
              f"{'---' if m == 'whole' else f'{pw:.3f}':>12s}{PAPER[m]:>+14.3f}")
        summary[m] = dict(dim=dim, rho_alpha100=float(v.mean()), null=float(nl[k].mean()),
                          p_null=float(pn), p_vs_whole=None if m == 'whole' else float(pw))

    print("\n  alpha sweep: mean rho per feature set (best alpha per row marked *)")
    print(f"  {'feature':24s}" + "".join(f"{f'a={a:g}':>11s}" for a in ALPHAS) + f"{'best vs whole@best':>21s}")
    wbest = np.nanmax([get('whole', i).mean() for i in range(len(ALPHAS))])
    wi = int(np.nanargmax([get('whole', i).mean() for i in range(len(ALPHAS))]))
    for m in MODES:
        means = [get(m, i).mean() for i in range(len(ALPHAS))]
        bi = int(np.nanargmax(means))
        pb = np.nan if m == 'whole' else ttest_rel(get(m, bi), get('whole', wi)).pvalue
        cells = "".join(f"{x:>+10.4f}{'*' if i == bi else ' '}" for i, x in enumerate(means))
        print(f"  {LABEL[m]:24s}{cells}{'---' if m == 'whole' else f'p={pb:.3f}':>21s}")
        summary[m]['sweep'] = {f'{a:g}': float(x) for a, x in zip(ALPHAS, means)}
        summary[m]['best_alpha'] = ALPHAS[bi]
        summary[m]['p_best_vs_whole_best'] = None if m == 'whole' else float(pb)
    json.dump(dict(summary=summary, alphas=ALPHAS, nnull=NNULL,
                   per_subject={str(s): RES[s] for s in SID}),
              open(os.path.join(OUT, 'r3_timefreq_infold.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r3_timefreq_infold.json")


if __name__ == '__main__':
    main()
