"""
Best-effort re-run of Plan 3 (within-subject) + Plan 2 (zero-shot to unseen odorant) with the ridge
penalty selected by NESTED CV (RidgeCV / GCV inside each training fold only -> no leakage), instead
of the fixed, over-regularized alpha=100. Reports numeric + text-axis, raw + detrend, alongside the
alpha=100 baseline recomputed in the same script for a clean comparison. t7hj2 source, 45 subj.
"""
import os, sys, glob, numpy as np

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 2 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir)))
# -----------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(PROJECT_ROOT)
from t7hj2_intensity_text import load, feats_bp, quantize, _resid, LADDER
from scipy.stats import spearmanr, ttest_1samp
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

D = 'raw_data/external_olfactory/lundstrom_t7hj2'
ALPHAS = np.logspace(-1, 4, 11); CODEMAP = {1:0,8:0,2:1,16:1,4:2,32:2,64:3}

def fit(Xtr, ytr, tuned):
    return (RidgeCV(alphas=ALPHAS) if tuned else Ridge(alpha=100.)).fit(Xtr, ytr)

def preds_within(F, r, idx, tuned, detrend):
    if detrend:
        F = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])]); r = _resid(r, idx)
    b = quantize(r); n = len(r); pn = np.zeros(n); pa = np.zeros(n); als = []
    E = ETEXT; ax = AXIS
    for tr, te in KFold(5, shuffle=True, random_state=0).split(F):
        sc = StandardScaler().fit(F[tr]); Xtr, Xte = sc.transform(F[tr]), sc.transform(F[te])
        mn = fit(Xtr, r[tr], tuned); pn[te] = mn.predict(Xte)
        mt = fit(Xtr, E[b[tr]], tuned); pa[te] = mt.predict(Xte) @ ax
        if tuned: als.append(getattr(mn, 'alpha_', np.nan))
    return spearmanr(pn, r).correlation, spearmanr(pa, r).correlation, (np.mean(als) if als else 100.)

def preds_loo(F, r, od, idx, tuned, detrend):
    if detrend:
        F = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])]); r = _resid(r, idx)
    E = ETEXT; ax = AXIS; wn = []; wa = []
    for H in [0, 1, 2]:
        te = od == H; tr = np.isin(od, [o for o in [0,1,2] if o != H]) | (od == 3)
        if te.sum() < 8 or tr.sum() < 20: continue
        sc = StandardScaler().fit(F[tr]); Xtr, Xte = sc.transform(F[tr]), sc.transform(F[te])
        b = quantize(r[tr])
        pn = fit(Xtr, r[tr], tuned).predict(Xte)
        pa = fit(Xtr, E[b], tuned).predict(Xte) @ ax
        if te.sum() >= 5:
            wn.append(spearmanr(pn, r[te]).correlation); wa.append(spearmanr(pa, r[te]).correlation)
    return (np.nanmean(wn) if wn else np.nan), (np.nanmean(wa) if wa else np.nan)

def main():
    global ETEXT, AXIS
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    ETEXT = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    AXIS = ETEXT[-1] - ETEXT[0]; AXIS /= np.linalg.norm(AXIS)
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    def prep(p):
        tr, ti, fs = load(p); F = feats_bp(tr, fs); r = ti[:,2].astype(float); idx = ti[:,1].astype(float)
        code = ti[:,0].astype(int); od = np.array([CODEMAP.get(c,-1) for c in code])
        ok = np.isfinite(r)&np.isfinite(idx)&np.isfinite(F).all(1)&(od>=0)
        o = np.argsort(idx[ok]); return int(os.path.basename(os.path.dirname(p))), F[ok][o], r[ok][o], od[ok][o], idx[ok][o]
    DATA = {s:(F,r,od,i) for s,F,r,od,i in Parallel(n_jobs=16)(delayed(prep)(p) for p in subs) if len(r)>=40}
    print(f"[tuned rerun] {len(DATA)} subjects | alpha grid {ALPHAS[0]:.1f}..{ALPHAS[-1]:.0f}\n")

    def agg(vals):
        v = np.array(vals, float); v = v[np.isfinite(v)]
        return v.mean(), ttest_1samp(v, 0).pvalue, int((v>0).sum()), len(v)

    print("========== PLAN 3 (within-subject CV) ==========")
    print(f"{'setting':22s}{'numeric rho':>13s}{'p':>8s}{'text-axis rho':>15s}{'p':>8s}{'mean alpha':>12s}")
    for detr in [False, True]:
        for tuned in [False, True]:
            R = Parallel(n_jobs=16)(delayed(preds_within)(*DATA[s][:2], DATA[s][3], tuned, detr) for s in DATA)
            nu = agg([x[0] for x in R]); ax = agg([x[1] for x in R]); al = np.mean([x[2] for x in R])
            lab = ('detrend' if detr else 'raw/CV') + (' | TUNED' if tuned else ' | a=100')
            print(f"{lab:22s}{nu[0]:>+13.3f}{nu[1]:>8.4f}{ax[0]:>+15.3f}{ax[1]:>8.4f}{al:>12.1f}")

    print("\n========== PLAN 2 (zero-shot to UNSEEN odorant, within-held) ==========")
    print(f"{'setting':22s}{'numeric rho':>13s}{'p':>8s}{'text-axis rho':>15s}{'p':>8s}")
    for detr in [False, True]:
        for tuned in [False, True]:
            R = Parallel(n_jobs=16)(delayed(preds_loo)(DATA[s][0],DATA[s][1],DATA[s][2],DATA[s][3], tuned, detr) for s in DATA)
            nu = agg([x[0] for x in R]); ax = agg([x[1] for x in R])
            lab = ('detrend' if detr else 'raw') + (' | TUNED' if tuned else ' | a=100')
            print(f"{lab:22s}{nu[0]:>+13.3f}{nu[1]:>8.4f}{ax[0]:>+15.3f}{ax[1]:>8.4f}")
    print("\n[read] TUNED (nested-CV alpha) vs the old a=100 baseline. Expect a modest rho gain (a=100 was "
          "over-regularized); no leakage since alpha is chosen inside training folds only.")

if __name__ == '__main__':
    main()
