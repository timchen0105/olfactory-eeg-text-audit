"""
THE DECIDING TEST: does the sentence-embedding geometry contribute ANYTHING, or is the surviving
"text-axis" readout also reproduced by an arbitrary ordered code?
=====================================================================================================
State of play. Under the strictest regime (zero-shot to an unseen odorant + acquisition-index detrend)
the readouts that survive are the NUMERIC one (+0.084) and the TEXT-AXIS projection (+0.076); discrete
phrase retrieval does not (+0.013, ns). Separately, a RANDOM 7-vector LADDER beats the phrase ladder on
retrieval ρ in 6/6 previously-run conditions and is more α-robust. But the *axis* readout — the only
text-space quantity that survives the strictest control — has never had its random control run. So it
is still formally possible that the SBERT axis direction carries something a random one does not.

This settles it. Three target codes, IDENTICAL pipeline (audited 24-d whole-trial band-power features,
ridge, same rung assignment from the per-trial ratings):
  text       : the 7 SBERT intensity phrases (384-d).            axis = E[6]-E[0]; retrieval = argmax cos
  rand x 20  : 7 random unit vectors (384-d), 20 INDEPENDENT DRAWS — the previous rand control used a
               single seed, which is a sample of one. 20 draws give the null band the text must beat.
  ordinal_1d : the rung INDEX itself, 0..6, as a plain scalar — no embedding at all. The minimal
               possible ordered code. If this matches text, "sentence embedding" adds literally nothing.
Regimes: cv / detrend / zs (leave-one-odorant-out, within-held scoring) / zs_detrend. NNULL=10
rating-shuffles per cell.

READING THE VERDICT (declared before running):
  If text_axis is INSIDE the 20-draw random band (and ~= ordinal_1d) -> the language geometry
    contributes nothing even for the axis readout; the honest claim is alignment to an ORDINAL
    INTENSITY SCALE, and "text" is only the presentation format. Abstract must say ordinal-not-lexical.
  If text_axis is significantly ABOVE the random band -> the SBERT geometry does real work, the
    "brain-to-text" framing is fully earned, and that is itself a positive finding worth reporting.
"""
import os, glob, json, warnings, numpy as np

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 2 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir)))
# -----------------------------------------------------------------------------
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
import sys
SCR = SCRIPT_DIR
sys.path.insert(0, SCR)
from t7hj2_intensity_text import load, feats_bp, quantize, retrieve_levels, LADDER, NRUNG, _resid
from t7hj2_timefreq_features import CODEMAP, D
from scipy.stats import spearmanr, ttest_rel, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

ALPHA = 100.0
NNULL = 10
NRAND = 20
REGIMES = ['cv', 'detrend', 'zs', 'zs_detrend']


def _fp(Ftr, Ttr, Fte):
    sc = StandardScaler().fit(Ftr)
    return Ridge(alpha=ALPHA).fit(sc.transform(Ftr), Ttr).predict(sc.transform(Fte))


def readouts(P, E, axis):
    """-> (axis projection, retrieved rung). E=None means the 1-d ordinal code."""
    if E is None:
        p = P.ravel()
        return p, np.clip(np.rint(p), 0, NRUNG - 1)
    return P @ axis, retrieve_levels(P, E)


def eval_one(F, r, od, E, axis, regime):
    """Return (axis_rho, ret_rho) for one target code under one regime."""
    n = len(r)
    tgt_dim = 1 if E is None else E.shape[1]
    if regime.startswith('zs'):
        av, rv, tv = [], [], []
        for H in (0, 1, 2):
            te = od == H
            tr = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)
            if te.sum() < 8 or tr.sum() < 20:
                continue
            b = quantize(r[tr])
            T = b.astype(float)[:, None] if E is None else E[b]
            a, q = readouts(np.atleast_2d(_fp(F[tr], T, F[te])).reshape(te.sum(), tgt_dim), E, axis)
            if te.sum() >= 5:
                av.append(spearmanr(a, r[te]).correlation)
                rv.append(spearmanr(q, r[te]).correlation)
        if len(av) < 2:
            return np.nan, np.nan
        return float(np.nanmean(av)), float(np.nanmean(rv))
    b = quantize(r)
    P = np.zeros((n, tgt_dim))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(F):
        T = b[tr].astype(float)[:, None] if E is None else E[b[tr]]
        P[te] = np.atleast_2d(_fp(F[tr], T, F[te])).reshape(len(te), tgt_dim)
    a, q = readouts(P, E, axis)
    return spearmanr(a, r).correlation, spearmanr(q, r).correlation


def run_subject(p, CODES, seed=0):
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
        Fx, rx = F, r
        if regime.endswith('detrend'):
            Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
            rx = _resid(r, idx)
        for name, (E, axis) in CODES.items():
            a, q = eval_one(Fx, rx, od, E, axis, regime)
            na, nq = np.nanmean([eval_one(Fx, rng.permutation(rx), od, E, axis, regime)
                                 for _ in range(NNULL)], axis=0)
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
    adj = np.mean([E_text[i] @ E_text[i + 1] for i in range(NRUNG - 1)])
    adjr = np.mean([CODES['rand00'][0][i] @ CODES['rand00'][0][i + 1] for i in range(NRUNG - 1)])
    print(f"[random-axis control] {len(subs)} subject files | {NRAND} random ladder draws | "
          f"{NNULL} rating-shuffles/cell")
    print(f"  ladder geometry: text adjacent-cos = {adj:+.3f} (smoothly ordered) vs "
          f"random adjacent-cos = {adjr:+.3f} (near-orthogonal)\n", flush=True)

    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, CODES) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    print(f"\n  usable subjects: {len(SID)}")

    def col(name, reg, i):
        v = np.array([RES[s][f'{name}|{reg}'][i] for s in SID], float)
        return v[np.isfinite(v)]

    summary = {}
    for METRIC, mi, mlabel in ((0, 0, 'AXIS projection (continuous)'), (1, 1, 'RETRIEVAL (discrete argmax)')):
        print("\n" + "=" * 104)
        print(f"  {mlabel}   — Spearman ρ vs true per-trial rating")
        print("=" * 104)
        print(f"{'regime':13s}{'text':>9s}{'null':>8s}{'p':>8s} | {'rand mean':>10s}{'rand range':>17s}"
              f" | {'ordinal_1d':>11s} | {'text vs rand p':>15s}{'text pctile':>13s}")
        for reg in REGIMES:
            t = col('text', reg, mi); tn = col('text', reg, mi + 2)
            o1 = col('ordinal_1d', reg, mi)
            per_draw = np.array([col(f'rand{i:02d}', reg, mi).mean() for i in range(NRAND)])
            per_subj_rand = np.mean([col(f'rand{i:02d}', reg, mi) for i in range(NRAND)], axis=0)
            p_tn = ttest_rel(t, tn).pvalue
            p_tr = ttest_rel(t, per_subj_rand).pvalue
            pct = 100.0 * np.mean(per_draw < t.mean())
            print(f"{reg:13s}{t.mean():>+9.3f}{tn.mean():>+8.3f}{p_tn:>8.4f} | "
                  f"{per_draw.mean():>+10.3f}{f'[{per_draw.min():+.3f},{per_draw.max():+.3f}]':>17s}"
                  f" | {o1.mean():>+11.3f} | {p_tr:>15.4f}{pct:>11.0f}%")
            summary.setdefault(mlabel, {})[reg] = dict(
                text=float(t.mean()), text_null=float(tn.mean()), p_text_vs_null=float(p_tn),
                rand_mean=float(per_draw.mean()), rand_min=float(per_draw.min()),
                rand_max=float(per_draw.max()), ordinal_1d=float(o1.mean()),
                p_text_vs_rand=float(p_tr), text_percentile_among_random=float(pct))

    print("\n" + "=" * 104)
    print("  VERDICT (strictest regime = zs_detrend, AXIS readout — the only text quantity that survived)")
    print("=" * 104)
    s = summary['AXIS projection (continuous)']['zs_detrend']
    inside = s['rand_min'] <= s['text'] <= s['rand_max']
    beats = (s['p_text_vs_rand'] < 0.05) and (s['text'] > s['rand_mean'])
    print(f"  text axis      = {s['text']:+.3f}")
    print(f"  random ladders = {s['rand_mean']:+.3f}  range [{s['rand_min']:+.3f}, {s['rand_max']:+.3f}] "
          f"over {NRAND} draws; text sits at the {s['text_percentile_among_random']:.0f}th percentile")
    print(f"  ordinal_1d (a plain integer 0..6, no embedding) = {s['ordinal_1d']:+.3f}")
    print(f"  paired text vs random: p = {s['p_text_vs_rand']:.4f}")
    if beats:
        print("  => TEXT WINS: the SBERT geometry does real work; 'brain-to-text' is fully earned.")
    else:
        print(f"  => TEXT DOES NOT WIN{' (inside the random band)' if inside else ''}: the language "
              "geometry contributes nothing beyond the ordinal rung assignment. Honest claim = alignment "
              "to an ORDINAL INTENSITY SCALE; 'text' is the presentation format, not the information "
              "source. The abstract must state ordinal-not-lexical.")
    # per-participant text-minus-random gaps, so the power claim in the paper's Limitations can be
    # recomputed without re-running this sweep (aggregates alone cannot support a power analysis).
    persub = {}
    for reg in REGIMES:
        rk = [k for k in CODES if k.startswith('rand')]
        persub[reg] = [
            {'sid': s,
             'text': RES[s][f'text|{reg}'][0],
             'rand': float(np.nanmean([RES[s][f'{k}|{reg}'][0] for k in rk]))}
            for s in SID if f'text|{reg}' in RES[s]]
    json.dump(dict(n_subjects=len(SID), n_random_draws=NRAND, nnull=NNULL, alpha=ALPHA,
                   text_adjacent_cos=float(adj), random_adjacent_cos=float(adjr),
                   per_subject=persub, summary=summary),
              open(os.path.join(SCR, 't7hj2_random_axis_control.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_random_axis_control.json")


if __name__ == '__main__':
    main()
