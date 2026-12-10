"""
Does a different MODEL or LOSS (that 'dares' to predict the extreme rungs 0/6) actually help?
Within-subject 5-fold CV on t7hj2 perceived-intensity (45 subj, 24-d source band-power).
Compares: ridge a=100 (shrinks to middle) / ridge a=1 (weak reg) / ridge+RANK-CALIBRATION /
balanced 7-class ordinal logistic (loss reweighted to predict all classes) / GradientBoosting.
Metrics: Spearman rho(pred,rating) = the INFORMATION; top-1 exact + adjacent-tolerant = the discrete
metric; extreme-rate = how often it predicts rung 0/6 (how much it 'dares'). Chance top-1 = 1/7.
Prediction: daring -> top-1 ticks up toward/above chance, but rho does NOT improve (signal-limited).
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
from t7hj2_intensity_text import load, feats_bp, quantize
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

D = 'raw_data/external_olfactory/lundstrom_t7hj2'; NR = 7

def value_bins(train_r, p):
    edges = np.quantile(train_r, np.arange(1, NR) / NR)
    return np.digitize(p, edges).clip(0, NR - 1)

def adj_score(pred, true, partial=0.5):
    d = np.abs(pred - true); return np.where(d == 0, 1.0, np.where(d == 1, partial, 0.0)).mean()

def run_subject(sid, F, r):
    n = len(r); b = quantize(r)
    kf = list(KFold(5, shuffle=True, random_state=0).split(F))
    preds = {k: np.zeros(n) for k in ['ridge100', 'ridge1', 'gbr']}
    rung = {k: np.zeros(n, int) for k in ['clf_bal']}
    for tr, te in kf:
        sc = StandardScaler().fit(F[tr]); Xtr, Xte = sc.transform(F[tr]), sc.transform(F[te])
        preds['ridge100'][te] = Ridge(alpha=100.).fit(Xtr, r[tr]).predict(Xte)
        preds['ridge1'][te]   = Ridge(alpha=1.).fit(Xtr, r[tr]).predict(Xte)
        preds['gbr'][te]      = GradientBoostingRegressor(n_estimators=100, max_depth=2, random_state=0).fit(Xtr, r[tr]).predict(Xte)
        clf = LogisticRegression(max_iter=2000, C=0.05, class_weight='balanced', multi_class='multinomial')
        rung['clf_bal'][te] = clf.fit(Xtr, b[tr]).predict(Xte)
    out = {}
    # regressors: rho + value-binned rung + rank-binned rung
    for k in ['ridge100', 'ridge1', 'gbr']:
        p = preds[k]; rv = value_bins(r, p); rr = quantize(p)     # value-bin (clusters mid) vs rank-bin (full range)
        out[k] = dict(rho=spearmanr(p, r).correlation,
                      top1_val=(rv == b).mean(), top1_rank=(rr == b).mean(),
                      adj_val=adj_score(rv, b), extreme_val=np.mean(np.isin(rv, [0, NR-1])),
                      extreme_rank=np.mean(np.isin(rr, [0, NR-1])))
    # ridge100 + explicit RANK-CALIBRATION is exactly ridge100 rank-binned -> show as its own row
    out['ridge100_rankcal'] = dict(rho=out['ridge100']['rho'], top1_val=out['ridge100']['top1_rank'],
                                   top1_rank=out['ridge100']['top1_rank'], adj_val=adj_score(quantize(preds['ridge100']), b),
                                   extreme_val=out['ridge100']['extreme_rank'], extreme_rank=out['ridge100']['extreme_rank'])
    # balanced classifier: predicts rung directly
    rc = rung['clf_bal']
    out['clf_bal'] = dict(rho=spearmanr(rc, r).correlation, top1_val=(rc == b).mean(), top1_rank=(rc == b).mean(),
                          adj_val=adj_score(rc, b), extreme_val=np.mean(np.isin(rc, [0, NR-1])), extreme_rank=np.mean(np.isin(rc, [0, NR-1])))
    return sid, out

def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    def prep(p):
        tr, ti, fs = load(p); F = feats_bp(tr, fs); r = ti[:, 2].astype(float)
        ok = np.isfinite(r) & np.isfinite(F).all(1)
        return int(os.path.basename(os.path.dirname(p))), F[ok], r[ok]
    DATA = {s: (F, r) for s, F, r in Parallel(n_jobs=16)(delayed(prep)(p) for p in subs) if len(r) >= 40}
    res = dict(Parallel(n_jobs=16)(delayed(run_subject)(s, *DATA[s]) for s in DATA))
    print(f"[model/loss test] {len(res)} subjects | chance top-1 = 1/7 = {1/7:.3f} | true extreme-rate = {2/7:.3f}\n")
    from scipy.stats import ttest_1samp
    order = ['ridge100', 'ridge1', 'gbr', 'ridge100_rankcal', 'clf_bal']
    name = {'ridge100':'Ridge a=100 (baseline)', 'ridge1':'Ridge a=1 (weak reg)', 'gbr':'GradientBoosting',
            'ridge100_rankcal':'Ridge + RANK-CALIBRATION', 'clf_bal':'balanced 7-class logistic (loss reweight)'}
    print(f"{'model':40s}{'rho':>8s}{'p(rho)':>9s}{'top1_val':>10s}{'top1_rank':>11s}{'adj':>7s}{'extreme%':>10s}")
    for k in order:
        rho = np.array([res[s][k]['rho'] for s in res]); t1v = np.mean([res[s][k]['top1_val'] for s in res])
        t1r = np.mean([res[s][k]['top1_rank'] for s in res]); adj = np.mean([res[s][k]['adj_val'] for s in res])
        exv = np.mean([res[s][k]['extreme_val'] for s in res])
        p = ttest_1samp(rho[np.isfinite(rho)], 0).pvalue
        print(f"{name[k]:40s}{np.nanmean(rho):>+8.3f}{p:>9.4f}{t1v:>10.3f}{t1r:>11.3f}{adj:>7.3f}{100*exv:>9.1f}%")
    print(f"\n{'':40s}{'':>8s}{'':>9s}{'(value-bin)':>10s}{'(rank-bin)':>11s}   chance top1={1/7:.3f}")
    print("\n[read] rho = the INFORMATION (signal-limited). top1_val = natural binning (clusters middle -> below chance). "
          "top1_rank / rank-calibration / balanced-clf = 'dares' to predict extremes (extreme% up) -> top-1 ~chance, "
          "but rho does NOT improve. => changing model/loss redistributes predictions, it does not create information.")

if __name__ == '__main__':
    main()
