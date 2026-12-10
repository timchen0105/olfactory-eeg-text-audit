"""
A dose-response that CAN be attributed: the learning curve.
===========================================================
The pseudo-trial averaging curve rises, but the rise cannot be assigned to the neural signal
because grouping trials by rank of the target smooths the target as well as the features
(`t7hj2_averaging_is_it_real.py`). The obvious control, random grouping, is not a clean isolation
either -- it averages away the between-group rating variance the model must predict. So that curve
is uninterpretable in both directions.

A learning curve has no such problem. Hold the TEST set completely fixed -- single trials, original
per-trial ratings, nothing averaged and nothing sorted -- and vary only how many TRAINING trials
the ridge is allowed to see. The target is never touched. If rho rises with training size, that is
a dose-response attributable to the model learning a real mapping, because nothing about the
evaluation changed.

DESIGN
  regime            zs_detrend (leave-one-odorant-out, per-split in-fold detrending)
  test set          every trial of the held-out odorant, single-trial, unmodified
  training fraction f in {0.2, 0.4, 0.6, 0.8, 1.0} of the remaining trials
  subsampling       NREP random draws per f, averaged (so f<1 is not one lucky subset)
  null              the target permuted within participant, same pipeline, NNULL draws
  scoring           Spearman within the held-out odorant, averaged over odorants then participants

Read: a monotone rise with a flat null is the honest version of the claim the averaging curve was
being used to make.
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

FRACS = [0.2, 0.4, 0.6, 0.8, 1.0]
NREP = int(os.environ.get('NREP', '8'))      # subsample draws per fraction
NNULL = int(os.environ.get('NNULL', '10'))


def cell(F, y, od, idx, frac, rng):
    """One value per participant: mean Spearman over the three held-out odorants."""
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    vals = []
    for H in (0, 1, 2):
        trn = np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3)
        te = od == H
        if trn.sum() < 20 or te.sum() < 8:
            continue
        rin = lambda v: v - Z @ np.linalg.lstsq(Z[trn], v[trn], rcond=None)[0]
        Fx = np.column_stack([rin(F[:, j]) for j in range(F.shape[1])])
        yy = rin(y)
        ti = np.where(trn)[0]
        m = max(15, int(round(frac * len(ti))))
        reps = 1 if frac >= 1.0 else NREP
        got = []
        for _ in range(reps):
            sub = ti if frac >= 1.0 else rng.choice(ti, size=min(m, len(ti)), replace=False)
            sc = StandardScaler().fit(Fx[sub])
            p = Ridge(alpha=ALPHA).fit(sc.transform(Fx[sub]), yy[sub]).predict(
                sc.transform(Fx[te]))
            if np.std(p) > 0:
                got.append(spearmanr(p, yy[te]).correlation)
        if got:
            vals.append(float(np.nanmean(got)))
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
    rng = np.random.default_rng(8080 + sid)
    out = {'n_trials': int(len(y))}
    for f in FRACS:
        out[f'f{f}'] = cell(F, y, od, idx, f, rng)
        out[f'NULL|f{f}'] = float(np.nanmean(
            [cell(F, rng.permutation(y), od, idx, f, rng) for _ in range(NNULL)]))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[learning curve] test set FIXED (single trials, untouched targets); "
          f"only training size varies\n  {NREP} subsamples/fraction, {NNULL} matched nulls\n",
          flush=True)
    R = Parallel(n_jobs=16)(delayed(run_subject)(p) for p in subs)
    RES = {s: d for s, d in R if d}
    ntr = np.mean([d['n_trials'] for d in RES.values()])
    print(f"  {len(RES)} participants, {ntr:.0f} trials each on average\n")

    print(f"{'train frac':>11s}{'~trials':>9s}{'rho':>10s}{'null':>9s}{'p':>9s}")
    out = {}
    for f in FRACS:
        v = np.array([RES[s][f'f{f}'] for s in RES], float)
        nl = np.array([RES[s][f'NULL|f{f}'] for s in RES], float)
        m = np.isfinite(v) & np.isfinite(nl)
        p = float(ttest_rel(v[m], nl[m]).pvalue) if m.sum() > 2 else np.nan
        # ~trials seen in training: fraction of the ~2/3 of trials that form a training split
        approx = f * ntr * 2 / 3
        print(f"{f:>11.1f}{approx:>9.0f}{np.nanmean(v[m]):>+10.4f}"
              f"{np.nanmean(nl[m]):>+9.4f}{p:>9.4f}")
        out[f'f{f}'] = dict(rho=float(np.nanmean(v[m])), null=float(np.nanmean(nl[m])),
                            p=p, n=int(m.sum()), approx_train_trials=float(approx))

    r = [out[f'f{f}']['rho'] for f in FRACS]
    print("\n================ VERDICT ================")
    print(f"  rho at 20% training = {r[0]:+.4f}   at 100% = {r[-1]:+.4f}   ratio {r[-1]/max(r[0],1e-9):.2f}x")
    print(f"  monotone increasing? {all(b >= a - 1e-9 for a, b in zip(r, r[1:]))}")
    print("  Nothing about the test set or the target changed across rows, so a rise here IS")
    print("  attributable to the model learning a real mapping -- unlike the averaging curve.")
    json.dump(out, open(os.path.join(SCR, 't7hj2_learning_curve.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
