"""
Camera-ready analysis D — graded tracking vs endpoint discrimination; rung counts.
=============================================================================
Random codes largely contrast the endpoints, so rung-wise results are needed to distinguish
graded intensity tracking from extreme-level discrimination: endpoint removal and
middle-rung-only correlations.

zs_detrend, in-fold (trend and quantiser fitted on the training split of each held-out odorant).
Test trials are assigned to rungs with the TRAINING quantile edges. For each code (numeric ridge
on the rating = Table 2; text ladder; plain integer; 20 random 7-point codes) we score
  full    Spearman over all held-out trials
  middle  Spearman over held-out trials in rungs 1..5 only (both endpoint rungs removed)
and the mean z-scored prediction per true rung (the rung profile). NNULL rating permutations
(the paper's across-trial null) for numeric and text.
"""
import os, sys, glob, json, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from t7hj2_intensity_text import load, feats_bp, LADDER, NRUNG
from t7hj2_timefreq_features import CODEMAP, D
from scipy.stats import spearmanr, ttest_rel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed

ALPHA = 100.0
NNULL = int(os.environ.get('NNULL', '200'))
NRAND = 20


def rungs_train(r):
    o = np.argsort(np.argsort(r)); return np.floor(o / len(r) * NRUNG).astype(int).clip(0, NRUNG - 1)


def evaluate(F, r, idx, od, CODES, want_profile):
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    full = {k: [] for k in CODES}; mid = {k: [] for k in CODES}
    prof = {k: [[] for _ in range(NRUNG)] for k in ('numeric', 'text')}
    tcount = np.zeros(NRUNG); trcount = []
    for H in (0, 1, 2):
        te = od == H; tr = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)
        if te.sum() < 8 or tr.sum() < 20:
            continue
        M = np.column_stack([F, r]); M = M - Z @ np.linalg.lstsq(Z[tr], M[tr], rcond=None)[0]
        Fx, rx = M[:, :-1], M[:, -1]
        b = rungs_train(rx[tr]); trcount.append(np.bincount(b, minlength=NRUNG))
        edges = np.quantile(rx[tr], np.arange(1, NRUNG) / NRUNG)
        bt = np.searchsorted(edges, rx[te], side='right')
        tcount += np.bincount(bt, minlength=NRUNG)
        m = (bt >= 1) & (bt <= NRUNG - 2)
        sc = StandardScaler().fit(Fx[tr]); Xtr, Xte = sc.transform(Fx[tr]), sc.transform(Fx[te])
        for k, (E, ax) in CODES.items():
            if k == 'numeric':
                p = Ridge(alpha=ALPHA).fit(Xtr, rx[tr]).predict(Xte)
            elif E is None:
                p = Ridge(alpha=ALPHA).fit(Xtr, b.astype(float)).predict(Xte)
            else:
                p = Ridge(alpha=ALPHA).fit(Xtr, E[b]).predict(Xte) @ ax
            full[k].append(spearmanr(p, rx[te]).correlation)
            if m.sum() >= 6:
                mid[k].append(spearmanr(p[m], rx[te][m]).correlation)
            if want_profile and k in prof:
                z = (p - p.mean()) / (p.std() + 1e-12)
                for g in range(NRUNG):
                    if (bt == g).any():
                        prof[k][g].append(float(z[bt == g].mean()))
    f = {k: float(np.nanmean(v)) if v else np.nan for k, v in full.items()}
    md = {k: float(np.nanmean(v)) if v else np.nan for k, v in mid.items()}
    pr = {k: [float(np.mean(v)) if v else np.nan for v in prof[k]] for k in prof}
    return f, md, pr, tcount, (np.array(trcount) if trcount else None)


def run_subject(p, CODES):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs = load(p); F = feats_bp(trials, fs)
    r = ti[:, 2].astype(float); idx = ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1)
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    o = np.argsort(idx[ok]); F, r, idx, od = F[ok][o], r[ok][o], idx[ok][o], od[ok][o]
    f, md, pr, tc, trc = evaluate(F, r, idx, od, CODES, True)
    rng = np.random.default_rng(4000 + sid)
    sub = {k: CODES[k] for k in ('numeric', 'text')}
    nulls = [evaluate(F, rng.permutation(r), idx, od, sub, False) for _ in range(NNULL)]
    nf = {k: float(np.nanmean([n[0][k] for n in nulls])) for k in sub}
    nm = {k: float(np.nanmean([n[1][k] for n in nulls])) for k in sub}
    return sid, dict(full=f, mid=md, prof=pr, test_counts=tc.tolist(),
                     train_counts=trc.tolist(), null_full=nf, null_mid=nm)


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    E = SentenceTransformer('all-MiniLM-L6-v2', device='cpu').encode(LADDER, normalize_embeddings=True).astype(np.float64)
    ax = E[-1] - E[0]; ax /= np.linalg.norm(ax)
    CODES = {'numeric': (None, None), 'text': (E, ax), 'integer': (None, None)}
    for i in range(NRAND):
        Er = np.random.default_rng(1000 + i).standard_normal((NRUNG, 384)); Er /= np.linalg.norm(Er, axis=1, keepdims=True)
        a = Er[-1] - Er[0]; CODES[f'rand{i:02d}'] = (Er, a / np.linalg.norm(a))
    print(f"[Rebuttal D: rungs] zs_detrend in-fold | {NNULL} nulls (numeric, text)\n", flush=True)
    R = Parallel(n_jobs=18)(delayed(run_subject)(p, CODES) for p in subs)
    RES = {s: d for s, d in R if d}; SID = sorted(RES)
    g = lambda part, k: np.array([RES[s][part][k] for s in SID], float)
    trc = np.concatenate([np.array(RES[s]['train_counts']) for s in SID])
    tc = np.sum([RES[s]['test_counts'] for s in SID], axis=0)
    print(f"  n = {len(SID)}")
    print(f"  training trials per rung (per participant x held-out split): min {trc.min()}, median {int(np.median(trc))}, "
          f"max {trc.max()}  (equal-frequency by construction)")
    print(f"  held-out trials per rung, summed over participants: {tc.astype(int).tolist()}\n")
    print(f"{'code':10s}{'full':>9s}{'middle (rungs 1-5)':>21s}{'p mid vs null':>15s}{'n>0 mid':>9s}")
    summ = {}
    for k in ('numeric', 'text', 'integer', 'random(20)'):
        if k == 'random(20)':
            fv = np.nanmean([g('full', f'rand{i:02d}') for i in range(NRAND)], 0)
            mv = np.nanmean([g('mid', f'rand{i:02d}') for i in range(NRAND)], 0); pm = np.nan
        else:
            fv, mv = g('full', k), g('mid', k)
            if k in ('numeric', 'text'):
                nm = g('null_mid', k); kk = np.isfinite(mv) & np.isfinite(nm); pm = ttest_rel(mv[kk], nm[kk]).pvalue
            else:
                pm = np.nan
        summ[k] = dict(full=float(np.nanmean(fv)), middle=float(np.nanmean(mv)),
                       p_mid_vs_null=None if np.isnan(pm) else float(pm), n_pos_mid=int(np.sum(mv > 0)))
        print(f"{k:10s}{np.nanmean(fv):>+9.4f}{np.nanmean(mv):>+21.4f}{'' if np.isnan(pm) else f'{pm:.4f}':>15s}"
              f"{int(np.sum(mv > 0)):>5d}/{len(SID)}")
    rs = np.nanmean([g('mid', f'rand{i:02d}') for i in range(NRAND)], 0)
    print(f"\n  middle rungs, text vs random: p = {ttest_rel(g('mid','text'), rs).pvalue:.4f};"
          f" text vs integer: p = {ttest_rel(g('mid','text'), g('mid','integer')).pvalue:.4f}")
    for k in ('numeric', 'text'):
        P = np.array([RES[s]['prof'][k] for s in SID], float)
        mono = [spearmanr(np.arange(NRUNG)[np.isfinite(row)], row[np.isfinite(row)]).correlation for row in P]
        print(f"  rung profile ({k}): mean z-scored prediction per rung 0..6 = "
              + " ".join(f"{x:+.2f}" for x in np.nanmean(P, 0))
              + f" | per-participant monotonicity rho median {np.nanmedian(mono):+.2f}")
        summ[f'profile_{k}'] = [float(x) for x in np.nanmean(P, 0)]
    json.dump(dict(summary=summ, test_counts=tc.tolist(), nnull=NNULL,
                   per_subject={str(s): RES[s] for s in SID}),
              open(os.path.join(OUT, 'r7_rungs.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r7_rungs.json   [check] full numeric = +0.0786, text = +0.0716")


if __name__ == '__main__':
    main()
