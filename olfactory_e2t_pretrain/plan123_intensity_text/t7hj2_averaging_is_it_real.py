"""
Does the averaging curve rise because the SIGNAL got cleaner, or because the TARGET got cleaner?
================================================================================================
Figure 1b claims "averaging k rating-matched trials raises rho roughly twofold, the dose-response
signature of a real but noise-limited effect". The pseudo-trial constructor is

    o = np.argsort(y)                      # sort by the TARGET under test
    ...average k consecutive trials...

so averaging groups trials that are adjacent in y and then averages y too. That reduces noise in
the target as well as in the features. A rise could therefore be partly trivial: a smoother target
is easier to predict regardless of what the EEG does.

TWO CONTROLS, same estimator, same k grid:
  SORTED  : group by rank of y  (what the paper does)
  RANDOM  : group k trials at random, then average -- features get exactly the same amount of
            noise reduction, but y is NOT systematically smoothed
If the rise appears under SORTED and not under RANDOM, the curve is target smoothing. If it
appears under both, averaging is genuinely denoising the EEG.

Also reports the PER-k SUBJECT COUNT, which the original never recorded: MIN_TEST=6 and the
len(ytr)<15 gate silently drop subjects as k grows, so the k=6 point is not computed on the same
45 participants as k=1.
"""
import os, sys, glob, json, warnings, numpy as np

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
SCR = SCRIPT_DIR
sys.path.insert(0, SCR)
from scipy.stats import spearmanr, ttest_rel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp, ALPHA
from t7hj2_timefreq_features import load_tv, CODEMAP

KS = [1, 2, 3, 4, 6]
NNULL = int(os.environ.get('NNULL', '10'))
MIN_TEST = 6


def group_avg(X, y, k, mode, rng):
    """Average k trials into one pseudo-trial. mode='sorted' groups by rank of y."""
    if k == 1:
        return X, y
    o = np.argsort(y) if mode == 'sorted' else rng.permutation(len(y))
    Xs, ys = X[o], y[o]
    n = len(ys) // k
    if n < 3:
        return None, None
    Xa = np.stack([Xs[i * k:(i + 1) * k].mean(0) for i in range(n)])
    ya = np.array([ys[i * k:(i + 1) * k].mean() for i in range(n)])
    return Xa, ya


def cell(F, y, od, idx, k, mode, rng):
    """zs_detrend, per-split in-fold detrend, within-block scoring."""
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    vals = []
    for H in (0, 1, 2):
        trn, te = np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3), od == H
        if trn.sum() < 20 or te.sum() < 8:
            continue
        rin = lambda v: v - Z @ np.linalg.lstsq(Z[trn], v[trn], rcond=None)[0]
        Fx = np.column_stack([rin(F[:, j]) for j in range(F.shape[1])])
        yy = rin(y)
        Xtr, ytr = group_avg(Fx[trn], yy[trn], k, mode, rng)
        Xte, yte = group_avg(Fx[te], yy[te], k, mode, rng)
        if Xtr is None or Xte is None or len(yte) < MIN_TEST or len(ytr) < 15:
            continue
        sc = StandardScaler().fit(Xtr)
        p = Ridge(alpha=ALPHA).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))
        if np.std(p) > 0:
            vals.append(spearmanr(p, yte).correlation)
    return float(np.nanmean(vals)) if len(vals) >= 2 else np.nan


def run_subject(p):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    F = feats_bp(trials, fs)
    y, idx = ti[:, 2].astype(float), ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = np.isfinite(y) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1)
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    o = np.argsort(idx[ok])
    F, y, idx, od = F[ok][o], y[ok][o], idx[ok][o], od[ok][o]
    rng = np.random.default_rng(555 + sid)
    out = {}
    for k in KS:
        for mode in ('sorted', 'random'):
            out[f'{mode}|k{k}'] = cell(F, y, od, idx, k, mode, rng)
            nulls = [cell(F, rng.permutation(y), od, idx, k, mode, rng) for _ in range(NNULL)]
            out[f'NULL|{mode}|k{k}'] = float(np.nanmean(nulls))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[averaging: signal or target smoothing?] {NNULL} matched nulls per cell\n", flush=True)
    R = Parallel(n_jobs=16)(delayed(run_subject)(p) for p in subs)
    RES = {s: d for s, d in R if d}
    print(f"  subjects loaded: {len(RES)}\n")

    print(f"{'k':>3s}  {'SORTED (paper)':>26s}  {'RANDOM grouping':>26s}")
    print(f"{'':3s}  {'rho':>8s}{'null':>9s}{'p':>9s}  {'rho':>8s}{'null':>9s}{'p':>9s}   n")
    out = {}
    for k in KS:
        row = {}
        ns = None
        for mode in ('sorted', 'random'):
            v = np.array([RES[s].get(f'{mode}|k{k}', np.nan) for s in RES], float)
            nl = np.array([RES[s].get(f'NULL|{mode}|k{k}', np.nan) for s in RES], float)
            m = np.isfinite(v) & np.isfinite(nl)
            row[mode] = (float(np.nanmean(v[m])), float(np.nanmean(nl[m])),
                         float(ttest_rel(v[m], nl[m]).pvalue) if m.sum() > 2 else np.nan,
                         int(m.sum()))
            if mode == 'sorted':
                ns = int(m.sum())
        s_, r_ = row['sorted'], row['random']
        print(f"{k:>3d}  {s_[0]:>+8.4f}{s_[1]:>+9.4f}{s_[2]:>9.4f}  "
              f"{r_[0]:>+8.4f}{r_[1]:>+9.4f}{r_[2]:>9.4f}  {ns:>3d}")
        out[f'k{k}'] = row

    s1, s6 = out['k1']['sorted'][0], out[f'k{KS[-1]}']['sorted'][0]
    r1, r6 = out['k1']['random'][0], out[f'k{KS[-1]}']['random'][0]
    print("\n================ VERDICT ================")
    print(f"  SORTED  k=1 -> k={KS[-1]}:  {s1:+.4f} -> {s6:+.4f}  ({s6/max(s1,1e-9):.2f}x)")
    print(f"  RANDOM  k=1 -> k={KS[-1]}:  {r1:+.4f} -> {r6:+.4f}  ({r6/max(r1,1e-9):.2f}x)")
    print(f"  per-k subject counts: {[out[f'k{k}']['sorted'][3] for k in KS]}"
          f"   <- the paper reports n=45 for every point")
    print("  If RANDOM also rises, averaging denoises the EEG. If only SORTED rises, the curve is")
    print("  the target getting smoother, and Figure 1b's 'dose-response' reading is wrong.")
    json.dump(out, open(os.path.join(SCR, 't7hj2_averaging_is_it_real.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
