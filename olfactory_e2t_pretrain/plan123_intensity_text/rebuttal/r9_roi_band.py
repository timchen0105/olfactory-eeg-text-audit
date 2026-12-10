"""
Camera-ready analysis E2 — band and ROI contributions, and how person-specific the weights are.
==========================================================================================
Band and ROI contributions, which bear on why each participant needs individual calibration
and on the observed cross-subject anti-prediction.

Features are 6 bands x 4 source ROIs, band-major (index = band*4 + roi). ROI order follows the
source study (cluster_and_linear_model.m): channels 1-2 = piriform cortex (PC), 3-4 = olfactory
bulb (OB); the release labels them cortex1..4 and does not name hemispheres.

1. Subset models, Table-2 raw read-out (numeric ridge on the rating, zero-shot, in-fold detrend,
   scored within the held-out odorant), NNULL across-trial permutations: full; each band alone;
   each ROI alone; PC only; OB only; full minus each band; full minus each ROI.
2. Weight consistency: standardized ridge weights per participant (averaged over the three
   held-out-odorant fits). Within-person reliability = Spearman between weights fitted on odd vs
   even trials of the same participant (same in-fold pipeline, all odorants). Between-person
   similarity = mean pairwise Spearman between different participants' weight vectors.
"""
import os, sys, glob, json, warnings, itertools, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from scipy.stats import spearmanr, ttest_rel, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp, BANDS
from t7hj2_timefreq_features import load_tv, CODEMAP

ALPHA = 100.0
NNULL = int(os.environ.get('NNULL', '200'))
BN = ['delta', 'theta', 'alpha', 'beta', 'low-gamma', 'high-gamma']
RN = ['PC-1', 'PC-2', 'OB-1', 'OB-2']
idx_of = lambda bands, rois: [b * 4 + r for b in bands for r in rois]
ALLB, ALLR = list(range(6)), list(range(4))
SUBSETS = {'full': idx_of(ALLB, ALLR)}
for b in ALLB:
    SUBSETS[f'band:{BN[b]}'] = idx_of([b], ALLR)
for r in ALLR:
    SUBSETS[f'roi:{RN[r]}'] = idx_of(ALLB, [r])
SUBSETS['region:PC'] = idx_of(ALLB, [0, 1]); SUBSETS['region:OB'] = idx_of(ALLB, [2, 3])
for b in ALLB:
    SUBSETS[f'minus band:{BN[b]}'] = [i for i in SUBSETS['full'] if i // 4 != b]
for r in ALLR:
    SUBSETS[f'minus roi:{RN[r]}'] = [i for i in SUBSETS['full'] if i % 4 != r]


def zs_raw(F, r, od, idx, cols):
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    acc = []
    for H in (0, 1, 2):
        te = od == H; tr = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)
        if te.sum() < 8 or tr.sum() < 20:
            continue
        M = np.column_stack([F[:, cols], r]); M = M - Z @ np.linalg.lstsq(Z[tr], M[tr], rcond=None)[0]
        X, y = M[:, :-1], M[:, -1]
        sc = StandardScaler().fit(X[tr])
        p = Ridge(alpha=ALPHA).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
        acc.append(spearmanr(p, y[te]).correlation)
    return float(np.nanmean(acc)) if len(acc) >= 2 else np.nan


def weights(F, r, od, idx, mask):
    """Standardized ridge weights, averaged over held-out-odorant fits, trials restricted to mask."""
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    W = []
    for H in (0, 1, 2):
        tr = (np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)) & mask
        if tr.sum() < 20:
            continue
        M = np.column_stack([F, r]); M = M - Z @ np.linalg.lstsq(Z[tr], M[tr], rcond=None)[0]
        X, y = M[:, :-1], M[:, -1]
        sc = StandardScaler().fit(X[tr])
        W.append(Ridge(alpha=ALPHA).fit(sc.transform(X[tr]), y[tr]).coef_)
    return np.mean(W, 0)


def run_subject(p):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    F = feats_bp(trials, fs)
    r, idx = ti[:, 2].astype(float), ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1)
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    o = np.argsort(idx[ok]); F, r, idx, od = F[ok][o], r[ok][o], idx[ok][o], od[ok][o]
    rng = np.random.default_rng(5000 + sid)
    out = {}
    perms = [rng.permutation(r) for _ in range(NNULL)]
    for name, cols in SUBSETS.items():
        out[name] = zs_raw(F, r, od, idx, cols)
        out[f'NULL|{name}'] = float(np.nanmean([zs_raw(F, rp, od, idx, cols) for rp in perms]))
    n = len(r); odd = (np.arange(n) % 2) == 1
    out['w_all'] = weights(F, r, od, idx, np.ones(n, bool)).tolist()
    out['w_odd'] = weights(F, r, od, idx, odd).tolist()
    out['w_even'] = weights(F, r, od, idx, ~odd).tolist()
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[Rebuttal E2: band / ROI / weight consistency] Int-A | zs_detrend in-fold raw read-out | {NNULL} nulls\n",
          flush=True)
    R = Parallel(n_jobs=18)(delayed(run_subject)(p) for p in subs)
    RES = {s: d for s, d in R if d}; SID = sorted(RES)
    g = lambda k: np.array([RES[s][k] for s in SID], float)
    full = g('full')
    print(f"  n = {len(SID)}   full model: {np.nanmean(full):+.4f}  (Table 2 raw in-fold: +0.0786)\n")
    print(f"{'subset':24s}{'dim':>5s}{'rho':>9s}{'null':>9s}{'p null':>9s}{'share of full':>15s}{'p vs full':>11s}")
    summ = {}
    for name, cols in SUBSETS.items():
        v, nl = g(name), g(f'NULL|{name}'); k = np.isfinite(v) & np.isfinite(nl)
        pn = ttest_rel(v[k], nl[k]).pvalue
        pf = np.nan if name == 'full' else ttest_rel(v[k], full[k]).pvalue
        share = np.nanmean(v) / np.nanmean(full)
        summ[name] = dict(dim=len(cols), rho=float(np.nanmean(v)), null=float(np.nanmean(nl)),
                          p_null=float(pn), share=float(share), p_vs_full=None if np.isnan(pf) else float(pf))
        print(f"{name:24s}{len(cols):>5d}{np.nanmean(v):>+9.4f}{np.nanmean(nl):>+9.4f}{pn:>9.4f}{share:>14.0%}"
              f"{'' if np.isnan(pf) else f'{pf:.4f}':>11s}")
        if name in ('band:high-gamma', 'roi:OB-2', 'region:OB', 'minus band:high-gamma'):
            print()
    W = np.array([RES[s]['w_all'] for s in SID]); Wo = np.array([RES[s]['w_odd'] for s in SID])
    We = np.array([RES[s]['w_even'] for s in SID])
    within = np.array([spearmanr(a, b).correlation for a, b in zip(Wo, We)])
    between = np.array([spearmanr(W[i], W[j]).correlation for i, j in itertools.combinations(range(len(W)), 2)])
    # between-person similarity using odd-half vs even-half of DIFFERENT people (same noise level as within)
    between_half = np.array([spearmanr(Wo[i], We[j]).correlation for i in range(len(W)) for j in range(len(W)) if i != j])
    sign_pos = (W > 0).mean(0)
    print("  weight consistency (standardized ridge weights, 24 features)")
    print(f"    within person  (odd vs even trials, same person): median rho {np.nanmedian(within):+.3f}, "
          f"mean {np.nanmean(within):+.3f}")
    print(f"    between persons (odd half of A vs even half of B): median rho {np.nanmedian(between_half):+.3f}, "
          f"mean {np.nanmean(between_half):+.3f}")
    print(f"    between persons (full weights, all pairs):         median rho {np.nanmedian(between):+.3f}")
    print(f"    within minus between (paired over persons): "
          f"{np.nanmean(within) - np.nanmean(between_half):+.3f}, p = "
          f"{ttest_rel(within, np.array([np.nanmean([spearmanr(Wo[i], We[j]).correlation for j in range(len(W)) if j != i]) for i in range(len(W))])).pvalue:.4g}")
    top = np.argsort(-np.abs(sign_pos - 0.5))[:6]
    print("    features with the most consistent sign across persons (share of participants with a positive weight):")
    print("     " + "; ".join(f"{BN[i // 4]}/{RN[i % 4]} {sign_pos[i]:.0%}" for i in top))
    print(f"    features where >= 70% of participants agree on the sign: {int(np.sum(np.abs(sign_pos - 0.5) >= 0.2))} of 24")
    summ['weights'] = dict(within_median=float(np.nanmedian(within)), within_mean=float(np.nanmean(within)),
                           between_half_median=float(np.nanmedian(between_half)),
                           between_half_mean=float(np.nanmean(between_half)),
                           between_full_median=float(np.nanmedian(between)),
                           sign_share_positive=[float(x) for x in sign_pos],
                           n_features_70pct_agree=int(np.sum(np.abs(sign_pos - 0.5) >= 0.2)))
    json.dump(dict(summary=summ, nnull=NNULL, per_subject={str(s): RES[s] for s in SID}),
              open(os.path.join(OUT, 'r9_roi_band.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r9_roi_band.json")


if __name__ == '__main__':
    main()
