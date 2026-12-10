"""Is the 'beautified' top-1 (dare to predict extremes) significantly above chance?
Balanced 7-class logistic + rank-calibrated ridge vs raw ridge. Per-subject top-1, tested vs
1/7 and vs a shuffle-null (permute true rungs, keep predictions) that accounts for the actual
prediction distribution."""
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
from t7hj2_intensity_text import load, feats_bp, quantize
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from scipy.stats import ttest_1samp, ttest_rel
from joblib import Parallel, delayed
D = 'raw_data/external_olfactory/lundstrom_t7hj2'; NR = 7

def run(sid, F, r):
    n = len(r); b = quantize(r); rng = np.random.default_rng(sid)
    rung = {'ridge_val': np.zeros(n, int), 'ridge_rankcal': np.zeros(n, int), 'clf_bal': np.zeros(n, int)}
    for tr, te in KFold(5, shuffle=True, random_state=0).split(F):
        sc = StandardScaler().fit(F[tr]); Xtr, Xte = sc.transform(F[tr]), sc.transform(F[te])
        p = Ridge(alpha=100.).fit(Xtr, r[tr]).predict(Xte)
        edges = np.quantile(r[tr], np.arange(1, NR) / NR)
        rung['ridge_val'][te] = np.digitize(p, edges).clip(0, NR-1)
        rung['clf_bal'][te] = LogisticRegression(max_iter=2000, C=0.05, class_weight='balanced',
                                                 multi_class='multinomial').fit(Xtr, b[tr]).predict(Xte)
    rung['ridge_rankcal'] = _rankcal(F, r)   # rank-calibrate ridge predictions -> full-range rungs
    out = {}
    for k, pr in rung.items():
        real = (pr == b).mean()
        nul = np.mean([(pr == rng.permutation(b)).mean() for _ in range(500)])
        out[k] = (real, nul)
    return sid, out

def _rankcal(F, r):
    n = len(r); pred = np.zeros(n)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(F):
        sc = StandardScaler().fit(F[tr]); pred[te] = Ridge(alpha=100.).fit(sc.transform(F[tr]), r[tr]).predict(sc.transform(F[te]))
    return quantize(pred)

def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    def prep(p):
        tr, ti, fs = load(p); F = feats_bp(tr, fs); r = ti[:,2].astype(float); ok = np.isfinite(r) & np.isfinite(F).all(1)
        return int(os.path.basename(os.path.dirname(p))), F[ok], r[ok]
    DATA = {s:(F,r) for s,F,r in Parallel(n_jobs=16)(delayed(prep)(p) for p in subs) if len(r) >= 40}
    res = dict(Parallel(n_jobs=16)(delayed(run)(s, *DATA[s]) for s in DATA))
    name = {'ridge_val':'ridge (natural value-bin)', 'ridge_rankcal':'ridge + RANK-CALIBRATION',
            'clf_bal':'balanced classifier (loss reweight)'}
    print(f"[top-1 significance] {len(res)} subj | chance 1/7 = {1/7:.4f}\n")
    print(f"{'model':38s}{'top-1':>8s}{'shufChance':>12s}{'p vs 1/7':>10s}{'p vs shuf':>11s}{'>chance':>9s}")
    for k in ['ridge_val','ridge_rankcal','clf_bal']:
        real = np.array([res[s][k][0] for s in res]); nul = np.array([res[s][k][1] for s in res])
        p17 = ttest_1samp(real, 1/7).pvalue; psh = ttest_rel(real, nul).pvalue
        print(f"{name[k]:38s}{real.mean():>8.4f}{nul.mean():>12.4f}{p17:>10.4f}{psh:>11.4f}{int((real>nul).sum()):>6d}/{len(real)}")
    print("\n[read] even if slightly >chance, top-1 ~0.15-0.16 = correct 1-in-6/7 = wrong ~84% of the time; "
          "the rank-calibration proved rho is UNCHANGED, so any top-1 bump is distribution-matching, not new info.")

if __name__ == '__main__':
    main()
