"""
Is the effect SNR-limited? Degrade the EEG instead of averaging it.
==================================================================
The natural way to argue "the effect is real but buried in noise" is pseudo-trial averaging, and
it does produce a rising curve. It cannot be used HERE, and the reason is structural rather than
technical:

  In a typical ERP study the target is the CONDITION (face vs house). Averaging trials within a
  condition leaves the condition label untouched, so averaging is pure denoising and entirely
  legitimate. In this study the target is the TRIAL'S OWN RATING, and what the model has to
  predict IS the trial-to-trial fluctuation. Averaging trials averages that fluctuation away --
  it deletes the thing being predicted. Any gain from averaging therefore comes from redefining
  the task to an easier one (predict a smoothed rating), not from measuring the same task better.
  That is why random grouping falls (it honestly destroys the fluctuation) and rating-sorted
  grouping rises (sorting re-arranges the fluctuation into an ordered ladder, a different task).

The same claim can be made in the opposite direction, where nothing is confounded: ADD noise to
the features and show the effect degrades. Only X is touched; the target, the task, the test set
and the splits are identical across rows. A monotone decline establishes that the effect depends
on EEG signal quality -- which is what "SNR-limited" means -- with no attribution problem.

Noise is added in units of each feature's own standard deviation, after in-fold detrending and
before standardisation, to both train and test (a worse recording degrades both).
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

SIGMAS = [0.0, 0.5, 1.0, 2.0, 4.0]        # multiples of each feature's own SD
NREP = int(os.environ.get('NREP', '8'))
NNULL = int(os.environ.get('NNULL', '10'))


def cell(F, y, od, idx, sigma, rng):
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
        sd = Fx.std(0, keepdims=True) + 1e-12
        reps = 1 if sigma == 0 else NREP
        got = []
        for _ in range(reps):
            Xn = Fx if sigma == 0 else Fx + sigma * sd * rng.standard_normal(Fx.shape)
            sc = StandardScaler().fit(Xn[trn])
            p = Ridge(alpha=ALPHA).fit(sc.transform(Xn[trn]), yy[trn]).predict(
                sc.transform(Xn[te]))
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
    rng = np.random.default_rng(606 + sid)
    out = {}
    for sg in SIGMAS:
        out[f's{sg}'] = cell(F, y, od, idx, sg, rng)
        out[f'NULL|s{sg}'] = float(np.nanmean(
            [cell(F, rng.permutation(y), od, idx, sg, rng) for _ in range(NNULL)]))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print("[SNR dose-response] target, task, test set and splits FIXED; only the EEG is degraded\n",
          flush=True)
    R = Parallel(n_jobs=16)(delayed(run_subject)(p) for p in subs)
    RES = {s: d for s, d in R if d}
    print(f"  {len(RES)} participants\n")
    print(f"{'noise added':>13s}{'rho':>10s}{'null':>9s}{'p':>9s}{'% of clean':>12s}")
    out = {}
    for sg in SIGMAS:
        v = np.array([RES[s][f's{sg}'] for s in RES], float)
        nl = np.array([RES[s][f'NULL|s{sg}'] for s in RES], float)
        m = np.isfinite(v) & np.isfinite(nl)
        p = float(ttest_rel(v[m], nl[m]).pvalue) if m.sum() > 2 else np.nan
        out[f's{sg}'] = dict(rho=float(np.nanmean(v[m])), null=float(np.nanmean(nl[m])), p=p)
        base = out['s0.0']['rho']
        print(f"{sg:>11.1f}sd{out[f's{sg}']['rho']:>+10.4f}{out[f's{sg}']['null']:>+9.4f}"
              f"{p:>9.4f}{100 * out[f's{sg}']['rho'] / base:>11.0f}%")
    r = [out[f's{sg}']['rho'] for sg in SIGMAS]
    print("\n================ VERDICT ================")
    print(f"  clean {r[0]:+.4f}  ->  +4 SD of noise {r[-1]:+.4f}   "
          f"({100 * r[-1] / max(r[0], 1e-9):.0f}% of clean)")
    print(f"  monotone decreasing? {all(b <= a + 1e-9 for a, b in zip(r, r[1:]))}")
    print("  Only the EEG changed across rows. A decline therefore shows the effect depends on")
    print("  EEG signal quality -- the SNR-limited claim -- with nothing else confounded.")
    json.dump(out, open(os.path.join(SCR, 't7hj2_snr_dose_response.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
