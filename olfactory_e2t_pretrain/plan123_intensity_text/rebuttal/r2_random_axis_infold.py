"""
Camera-ready analysis C1 — Table 3 (text vs 20 random 7-point codes vs plain integer) rerun with
EVERY preprocessing step fitted on training data only.
=========================================================================================
The submitted Table 3 predates the
in-fold correction: `t7hj2_random_axis_control.py` residualises features and ratings on the
acquisition trend over ALL of a participant's trials before splitting. Moreover,
the leak's size on the headline (~0.004-0.005) is comparable to Table 3's text/random/integer
spread (0.006), so "the same leak for every arm" does not establish that the contrasts survive.

Changes relative to the original script (and nothing else):
  * detrend fitted on the training split only (each CV fold / each held-out-odorant split),
    then applied to both sides -- the Table-2 convention;
  * in the cv/detrend regimes the 7-rung quantiser is fitted on the training ratings only (the
    original quantised all ratings before the split, which lets test ratings move the bin
    edges); the zero-shot regimes already did this;
  * matched null raised from 10 to NNULL (default 200) rating permutations, for text and integer.
Identical: features, ridge alpha=100, StandardScaler on train, KFold(5, shuffle, seed 0), the 20
random ladders (seeds 1000..1019), the SBERT ladder, the axis and retrieval read-outs, scoring.
"""
import os, sys, glob, json, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from t7hj2_intensity_text import load, feats_bp, retrieve_levels, LADDER, NRUNG
from t7hj2_timefreq_features import CODEMAP, D
from scipy.stats import spearmanr, ttest_rel, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

ALPHA = float(os.environ.get('ALPHA', '100'))
NNULL = int(os.environ.get('NNULL', '200'))
NRAND = 20
REGIMES = ['cv', 'detrend', 'zs', 'zs_detrend']


def rungs_train(r_train, nb=NRUNG):
    """Byte-for-byte the original rank-based quantiser, applied to training ratings only."""
    order = np.argsort(np.argsort(r_train))
    return np.floor(order / len(r_train) * nb).astype(int).clip(0, nb - 1)


def _fp(Ftr, Ttr, Fte):
    sc = StandardScaler().fit(Ftr)
    return Ridge(alpha=ALPHA).fit(sc.transform(Ftr), Ttr).predict(sc.transform(Fte))


def readouts(P, E, axis):
    if E is None:
        p = P.ravel()
        return p, np.clip(np.rint(p), 0, NRUNG - 1)
    return P @ axis, retrieve_levels(P, E)


def trend(idx, trn):
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    return lambda v: v - Z @ np.linalg.lstsq(Z[trn], v[trn], rcond=None)[0]


def eval_one(F, r, idx, od, E, axis, regime):
    dt = regime.endswith('detrend')
    tgt_dim = 1 if E is None else E.shape[1]
    if regime.startswith('zs'):
        av, rv = [], []
        for H in (0, 1, 2):
            te = od == H
            tr = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)
            if te.sum() < 8 or tr.sum() < 20:
                continue
            if dt:
                rin = trend(idx, tr)
                Fx = np.column_stack([rin(F[:, j]) for j in range(F.shape[1])]); rx = rin(r)
            else:
                Fx, rx = F, r
            b = rungs_train(rx[tr])
            T = b.astype(float)[:, None] if E is None else E[b]
            a, q = readouts(np.atleast_2d(_fp(Fx[tr], T, Fx[te])).reshape(te.sum(), tgt_dim), E, axis)
            av.append(spearmanr(a, rx[te]).correlation)
            rv.append(spearmanr(q, rx[te]).correlation)
        if len(av) < 2:
            return np.nan, np.nan
        return float(np.nanmean(av)), float(np.nanmean(rv))
    n = len(r)
    A, Q, RT = np.zeros(n), np.zeros(n), np.zeros(n)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(F):
        trm = np.zeros(n, bool); trm[tr] = True
        if dt:
            rin = trend(idx, trm)
            Fx = np.column_stack([rin(F[:, j]) for j in range(F.shape[1])]); rx = rin(r)
        else:
            Fx, rx = F, r
        b = rungs_train(rx[tr])
        T = b.astype(float)[:, None] if E is None else E[b]
        a, q = readouts(np.atleast_2d(_fp(Fx[tr], T, Fx[te])).reshape(len(te), tgt_dim), E, axis)
        A[te], Q[te], RT[te] = a, q, rx[te]
    return spearmanr(A, RT).correlation, spearmanr(Q, RT).correlation


def run_subject(p, CODES):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs = load(p)
    F = feats_bp(trials, fs)
    r = ti[:, 2].astype(float); idx = ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1)
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    o = np.argsort(idx[ok])
    F, r, idx, od = F[ok][o], r[ok][o], idx[ok][o], od[ok][o]
    rng = np.random.default_rng(900 + sid)
    out = {}
    for regime in REGIMES:
        for name, (E, axis) in CODES.items():
            a, q = eval_one(F, r, idx, od, E, axis, regime)
            if name in ('text', 'ordinal_1d'):
                nl = np.array([eval_one(F, rng.permutation(r), idx, od, E, axis, regime)
                               for _ in range(NNULL)])
                na, nq = np.nanmean(nl, axis=0)
            else:
                na = nq = np.nan
            out[f'{name}|{regime}'] = (float(a), float(q), float(na), float(nq))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_text = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    ax_t = E_text[-1] - E_text[0]; ax_t /= np.linalg.norm(ax_t)
    CODES = {'text': (E_text, ax_t), 'ordinal_1d': (None, None)}
    for i in range(NRAND):
        Er = np.random.default_rng(1000 + i).standard_normal((NRUNG, 384))
        Er /= np.linalg.norm(Er, axis=1, keepdims=True)
        axr = Er[-1] - Er[0]; axr /= np.linalg.norm(axr)
        CODES[f'rand{i:02d}'] = (Er, axr)
    print(f"[Rebuttal C1: Table 3 in-fold] {len(subs)} files | {NRAND} random ladders | "
          f"{NNULL} nulls (text, integer) | alpha={ALPHA:g}\n", flush=True)
    R = Parallel(n_jobs=18)(delayed(run_subject)(p, CODES) for p in subs)
    RES = {s: d for s, d in R if d}; SID = sorted(RES)
    print(f"  n = {len(SID)}")
    col = lambda name, reg, i: np.array([RES[s][f'{name}|{reg}'][i] for s in SID], float)

    summary = {}
    for mi, label in ((0, 'AXIS'), (1, 'RETRIEVAL')):
        print(f"\n  {label} read-out — Spearman rho vs held-out rating")
        print(f"{'regime':12s}{'text':>8s}{'null':>8s}{'p_null':>8s} |{'rand':>8s}{'rand range':>18s} |"
              f"{'integer':>9s}{'p_null':>8s} |{'p text-rand':>12s}{'p text-int':>11s}")
        for reg in REGIMES:
            t, tn = col('text', reg, mi), col('text', reg, mi + 2)
            o1, o1n = col('ordinal_1d', reg, mi), col('ordinal_1d', reg, mi + 2)
            per_draw = np.array([np.nanmean(col(f'rand{i:02d}', reg, mi)) for i in range(NRAND)])
            rs = np.nanmean([col(f'rand{i:02d}', reg, mi) for i in range(NRAND)], axis=0)
            k = np.isfinite(t) & np.isfinite(tn) & np.isfinite(rs) & np.isfinite(o1) & np.isfinite(o1n)
            p_tn = ttest_rel(t[k], tn[k]).pvalue; p_on = ttest_rel(o1[k], o1n[k]).pvalue
            p_tr = ttest_rel(t[k], rs[k]).pvalue; p_to = ttest_rel(t[k], o1[k]).pvalue
            gap = t[k] - rs[k]
            ci = (gap.mean() - 1.96 * gap.std(ddof=1) / np.sqrt(k.sum()),
                  gap.mean() + 1.96 * gap.std(ddof=1) / np.sqrt(k.sum()))
            print(f"{reg:12s}{t[k].mean():>+8.3f}{tn[k].mean():>+8.3f}{p_tn:>8.4f} |{per_draw.mean():>+8.3f}"
                  f"{f'[{per_draw.min():+.3f},{per_draw.max():+.3f}]':>18s} |{o1[k].mean():>+9.3f}"
                  f"{p_on:>8.4f} |{p_tr:>12.4f}{p_to:>11.4f}")
            summary[f'{label}|{reg}'] = dict(
                text=float(t[k].mean()), text_null=float(tn[k].mean()), p_text_null=float(p_tn),
                rand_mean=float(per_draw.mean()), rand_min=float(per_draw.min()),
                rand_max=float(per_draw.max()), integer=float(o1[k].mean()),
                integer_null=float(o1n[k].mean()), p_integer_null=float(p_on),
                p_text_vs_rand=float(p_tr), p_text_vs_integer=float(p_to),
                gap_text_minus_rand=float(gap.mean()), gap_ci95=[float(ci[0]), float(ci[1])],
                gap_sd=float(gap.std(ddof=1)), n=int(k.sum()))
    print("\n  text-minus-random gap (AXIS), mean and 95% CI over participants:")
    for reg in REGIMES:
        s = summary[f'AXIS|{reg}']
        print(f"    {reg:12s}{s['gap_text_minus_rand']:+.4f}  [{s['gap_ci95'][0]:+.4f}, {s['gap_ci95'][1]:+.4f}]"
              f"  sd={s['gap_sd']:.4f}  n={s['n']}")
    tag = '' if ALPHA == 100 else f'_alpha{ALPHA:g}'
    json.dump(dict(summary=summary, nnull=NNULL, alpha=ALPHA,
                   per_subject={str(s): RES[s] for s in SID}),
              open(os.path.join(OUT, f'r2_random_axis_infold{tag}.json'), 'w'), indent=1)
    print(f"\n[saved] rebuttal/r2_random_axis_infold{tag}.json")
    print("[compare] paper Table 3 (leaky, AXIS): cv +0.069/+0.060/+0.084 p=.21 | detrend +0.055/+0.063/"
          "+0.060 p=.21 | zs +0.086/+0.095/+0.124 p=.41 | zs-detrend +0.076/+0.078/+0.082 p=.84")


if __name__ == '__main__':
    main()
