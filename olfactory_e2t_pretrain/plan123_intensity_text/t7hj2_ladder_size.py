"""
Does SHRINKING the ladder (7 -> 5 -> 3 -> 2 phrases) let the text embedding earn its place?
===========================================================================================
MECHANISM UNDER TEST. We diagnosed the text ladder's failure as similarity-induced shrinkage: the
7 SBERT phrases have adjacent-cosine +0.789 (near-orthogonal random codes: +0.035), so ridge
shrinkage collapses predictions onto the middle rungs — small absolute error, poor ordering. Fewer
rungs means semantically farther-apart phrases, hence lower adjacent-cosine, hence less collapse.
PREDICTION: if the mechanism is right, the text-minus-random gap should CLOSE monotonically as the
ladder shrinks, and it should track adjacent-cosine. Confirming that is a real methodological
finding ("sentence-embedding ladders fail in proportion to their mutual similarity") even if text
never actually beats random.

DESIGN. The k=5/3/2 ladders are SUBSETS of the audited 7-phrase ladder — identical wording, only the
count changes — so nothing is confounded with rephrasing.

TWO FAIRNESS CONTROLS THAT THIS COMPARISON REQUIRES:
  * CEILING. Coarser bins cap Spearman against the continuous rating by construction. We therefore
    compute ceiling_k = Spearman(true rung_k, true rating) per subject and report the NORMALISED
    rho/ceiling alongside the raw value. Comparing raw rho across k would penalise small k unfairly.
  * RANDOM CODES AT THE SAME k. 20 independent random k-vector codes per k, so "text vs random" is
    always judged against a band, never a single draw.
Also reported: collapse (distinct rungs used / k) and top-1 with its k-dependent chance 1/k — top-1
rises trivially as k falls, so it is shown only to prevent it being misread as improvement.

WHAT THIS CANNOT DO. It cannot rescue the open-vocabulary (unseen-phrase) claim: with k rungs the
gallery-permutation control has only k! permutations, so the exact-p floor is 1/k! = 1/6 = 0.167 at
k=3 and 1/120 = 0.0083 at k=5. Below k=5 that control is mathematically incapable of reaching
significance, so shrinking the ladder trades one testable claim away for another.
"""
import os, glob, json, math, warnings, numpy as np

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
from t7hj2_intensity_text import load, feats_bp, quantize, retrieve_levels, LADDER, _resid
from t7hj2_timefreq_features import CODEMAP, D
from scipy.stats import spearmanr, ttest_rel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

ALPHA = 100.0
NRAND = 20
NNULL = 10
REGIMES = ['cv', 'detrend', 'zs', 'zs_detrend']
# subsets of the audited 7-phrase ladder: wording identical, only the count changes
SUBSETS = {7: [0, 1, 2, 3, 4, 5, 6], 5: [0, 2, 3, 5, 6], 3: [0, 3, 6], 2: [0, 6]}


def _fp(Xtr, Ttr, Xte):
    sc = StandardScaler().fit(Xtr)
    return Ridge(alpha=ALPHA).fit(sc.transform(Xtr), Ttr).predict(sc.transform(Xte))


def eval_code(F, r, od, E, k, regime):
    """E = (k x d) gallery, or None for the plain-integer code. -> (rho vs rating, frac rungs used)"""
    dim = 1 if E is None else E.shape[1]
    splits = ([(np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3), od == H)
               for H in (0, 1, 2)] if regime.startswith('zs')
              else [(np.isin(np.arange(len(r)), tr), np.isin(np.arange(len(r)), te))
                    for tr, te in KFold(5, shuffle=True, random_state=0).split(F)])
    pr, tv = [], []
    for trn, te in splits:
        if te.sum() < 5 or trn.sum() < 20:
            continue
        b = quantize(r[trn], k)
        T = b.astype(float)[:, None] if E is None else E[b]
        P = np.atleast_2d(_fp(F[trn], T, F[te])).reshape(int(te.sum()), dim)
        g = np.clip(np.rint(P.ravel()), 0, k - 1) if E is None else retrieve_levels(P, E)
        pr.append(g); tv.append(r[te])
    if len(tv) < 2:
        return np.nan, np.nan, np.nan
    pr = np.concatenate(pr); tv = np.concatenate(tv)
    top1 = float((pr == quantize(tv, k)).mean())
    return float(spearmanr(pr, tv).correlation), len(np.unique(pr)) / k, top1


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
    rng = np.random.default_rng(77 + sid)
    out = {}
    for k in SUBSETS:
        out[f'ceiling|{k}'] = float(spearmanr(quantize(r, k), r).correlation)
    for regime in REGIMES:
        Fx, rx = F, r
        if regime.endswith('detrend'):
            Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
            rx = _resid(r, idx)
        for k in SUBSETS:
            for cname, E in CODES[k].items():
                rho, frac, t1 = eval_code(Fx, rx, od, E, k, regime)
                out[f'{cname}|{k}|{regime}'] = (rho, frac, t1)
            nl = [eval_code(Fx, rng.permutation(rx), od, CODES[k]['text'], k, regime)[0]
                  for _ in range(NNULL)]
            out[f'NULL|{k}|{regime}'] = float(np.nanmean(nl))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E7 = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    CODES, ADJ = {}, {}
    for k, idxs in SUBSETS.items():
        Ek = E7[idxs]
        ADJ[k] = float(np.mean([Ek[i] @ Ek[i + 1] for i in range(k - 1)]))
        CODES[k] = {'text': Ek, 'ordinal_1d': None}
        for j in range(NRAND):
            Er = np.random.default_rng(3000 + 10 * k + j).standard_normal((k, 384))
            CODES[k][f'rand{j:02d}'] = Er / np.linalg.norm(Er, axis=1, keepdims=True)
    print(f"[ladder size] {len(subs)} subject files | k in {list(SUBSETS)} | {NRAND} random codes/k\n")
    print("Ladder geometry — the mechanism variable (lower adjacent-cos = phrases further apart):")
    print(f"{'k':>4s}{'phrases used':>62s}{'adjacent-cos':>14s}{'chance top-1':>14s}")
    for k, idxs in SUBSETS.items():
        short = " | ".join(LADDER[i].split(',')[0][:16] for i in idxs)
        print(f"{k:>4d}{short[:60]:>62s}{ADJ[k]:>+14.3f}{1.0/k:>14.3f}")
    print(f"   (random codes sit near 0.00 at every k)\n", flush=True)

    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, CODES) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    print(f"\n  usable subjects: {len(SID)}")

    def col(key, i=0):
        v = np.array([RES[s][key][i] if isinstance(RES[s][key], tuple) else RES[s][key]
                      for s in SID if key in RES[s]], float)
        return v[np.isfinite(v)]

    summary = {}
    for regime in REGIMES:
        print("\n" + "=" * 108)
        print(f"  regime = {regime}")
        print("=" * 108)
        print(f"{'k':>3s}{'adjCos':>9s}{'ceiling':>9s} | {'text ρ':>8s}{'norm':>7s}{'used':>6s} | "
              f"{'rand ρ (mean)':>14s}{'range':>17s} | {'ordinal ρ':>10s} | {'text pctile':>12s}"
              f"{'p vs rand':>11s}")
        for k in SUBSETS:
            ceil = col(f'ceiling|{k}').mean()
            t = col(f'text|{k}|{regime}'); tu = col(f'text|{k}|{regime}', 1)
            o1 = col(f'ordinal_1d|{k}|{regime}')
            per = np.array([col(f'rand{j:02d}|{k}|{regime}').mean() for j in range(NRAND)])
            psub = np.mean([col(f'rand{j:02d}|{k}|{regime}') for j in range(NRAND)], axis=0)
            pct = 100.0 * np.mean(per < t.mean())
            pv = ttest_rel(t, psub).pvalue if len(t) == len(psub) else np.nan
            print(f"{k:>3d}{ADJ[k]:>+9.3f}{ceil:>9.3f} | {t.mean():>+8.3f}{t.mean()/ceil:>7.3f}"
                  f"{tu.mean():>6.2f} | {per.mean():>+14.3f}"
                  f"{f'[{per.min():+.3f},{per.max():+.3f}]':>17s} | {o1.mean():>+10.3f} | "
                  f"{pct:>11.0f}%{pv:>11.4f}")
            summary.setdefault(regime, {})[k] = dict(
                adj_cos=ADJ[k], ceiling=float(ceil), text=float(t.mean()),
                text_norm=float(t.mean() / ceil), frac_rungs_used=float(tu.mean()),
                rand_mean=float(per.mean()), rand_min=float(per.min()), rand_max=float(per.max()),
                ordinal=float(o1.mean()), text_percentile=float(pct),
                p_text_vs_rand=float(pv), top1=float(col(f'text|{k}|{regime}', 2).mean()),
                chance=1.0 / k)

    print("\n" + "=" * 108)
    print("  MECHANISM TEST — does the text-minus-random gap close as the phrases move apart?")
    print("=" * 108)
    print(f"{'regime':13s}" + "".join(f"{'k=' + str(k):>16s}" for k in SUBSETS))
    print(f"{'':13s}" + "".join(f"{'(text - rand)':>16s}" for _ in SUBSETS))
    for regime in REGIMES:
        row = f"{regime:13s}"
        for k in SUBSETS:
            s = summary[regime][k]
            row += f"{s['text'] - s['rand_mean']:>+16.3f}"
        print(row)
    print(f"\n  adjacent-cos by k: " + "  ".join(f"k={k}:{ADJ[k]:+.3f}" for k in SUBSETS))
    print("  If the gap closes monotonically as adjacent-cos falls, the similarity-shrinkage")
    print("  mechanism is confirmed. If text still never exceeds the random band, shrinking the")
    print("  ladder does not make the embedding informative — it only makes it less harmful.")
    print("\n  top-1 (rises trivially with smaller k — NOT an improvement):")
    print(f"{'regime':13s}" + "".join(f"{'k=' + str(k):>18s}" for k in SUBSETS))
    for regime in REGIMES:
        row = f"{regime:13s}"
        for k in SUBSETS:
            s = summary[regime][k]
            row += f"{s['top1']:>11.3f}/{s['chance']:.2f}"
        print(row)

    json.dump(dict(n_subjects=len(SID), subsets={str(k): v for k, v in SUBSETS.items()},
                   adjacent_cos={str(k): ADJ[k] for k in ADJ},
                   permutation_floor={str(k): 1.0 / math.factorial(k) for k in SUBSETS},
                   summary={r: {str(k): v for k, v in d.items()} for r, d in summary.items()}),
              open(os.path.join(SCR, 't7hj2_ladder_size.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_ladder_size.json")
    print("[note] gallery-permutation p floor is 1/k!: k=7 -> 0.0002, k=5 -> 0.0083, k=3 -> 0.1667, "
          "k=2 -> 0.5000. Shrinking the ladder makes the open-vocabulary control untestable below k=5.")


if __name__ == '__main__':
    main()
