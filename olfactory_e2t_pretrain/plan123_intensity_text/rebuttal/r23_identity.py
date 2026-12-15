"""
Camera-ready analysis r23 — odor identity under the paper's controls
====================================================================
The published paper reports that odor identity does not align ("What Does Not Align", the
contributions list and the abstract). The exploratory identity runs behind that sentence
(July 2026; Int-B2 six-way 0.165 against chance 0.167, Kato ten-way 0.10) were not kept, so this
script, written after publication (2026-12-15), re-implements the test so that the claim has
code. It is a re-implementation, not the original run.

Test. Within each participant, the delivered odorant is predicted from the paper's features by
ridge regression (alpha = 100, fixed as everywhere in the paper) onto one-hot targets, the
predicted odorant being the arg max. Standardization and, in the `detrend` regime, residualization
on the linear and quadratic acquisition index are fitted on the training folds only (5-fold
stratified cross-validation, seed 0). Every odorant is seen in training, so this asks whether
identity is decodable at all: a more lenient test than alignment to unseen odorants.
Score: balanced accuracy (chance 1/k). Matched null: the participant's odor labels are permuted
and the whole pipeline is rerun, 200 draws. Across participants: paired t-test and Wilcoxon
signed-rank test of each participant's score against their own null mean, and a percentile
bootstrap 95% CI of the null-corrected score (10,000 resamples), as in the paper.

Datasets and features (trial selection copied from the scripts behind the paper):
  Int-A  (3 odorants, both concentrations pooled; clean-air trials excluded): the 24 log band
         powers and the trial selection of rebuttal/r2_random_axis_infold.py.
  Int-B2 (6 odorants) and Int-B1 (4 odorants): the 24 log band powers and the trial selection of
         fqw2m_multitarget.py (trials with all three ratings; at least 40 trials).
  Kato   (10 odorants): the 320 ERP-amplitude features (64 channels x 5 bins, 100-1300 ms, the
         pre-declared primary window) used by the Kato analyses (kato_plan1_valence.load_subject);
         the acquisition index is the trial order in the file.
Diagnostic: the share of adjacent trials (in acquisition order) that repeat an odorant, against
the share expected under random order (sum of squared class shares). A sequence that avoids
repeats, combined with slow drift, can push undetrended accuracy BELOW its permutation null,
because a trial's temporal neighbours in the training folds are then mostly other odorants.
"""
import os, sys, glob, json, zlib, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from t7hj2_intensity_text import load, feats_bp
from t7hj2_timefreq_features import CODEMAP, D
import fqw2m_loader
import kato_plan1_valence as kato
from scipy.stats import ttest_rel, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from joblib import Parallel, delayed

ALPHA = 100.0
NNULL = int(os.environ.get('NNULL', '200'))
REGIMES = ['cv', 'detrend']
DIMS = ['intensity', 'familiarity', 'pleasantness']
KATO_WIN = '100_1300'


def score(F, y, idx, detrend):
    k = int(y.max()) + 1
    pred = np.empty_like(y)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(F, y):
        if detrend:
            Z = np.column_stack([np.ones_like(idx), idx, idx ** 2])
            Fx = F - Z @ np.linalg.lstsq(Z[tr], F[tr], rcond=None)[0]
        else:
            Fx = F
        sc = StandardScaler().fit(Fx[tr])
        m = Ridge(alpha=ALPHA).fit(sc.transform(Fx[tr]), np.eye(k)[y[tr]])
        pred[te] = m.predict(sc.transform(Fx[te])).argmax(1)
    return float(balanced_accuracy_score(y, pred))


def evaluate(dataset, pid, F, y, idx):
    _, y = np.unique(y, return_inverse=True)                 # labels 0..k-1
    rng = np.random.default_rng(zlib.crc32(f'r23|{dataset}|{pid}'.encode()))
    perms = [rng.permutation(y) for _ in range(NNULL)]
    out = dict(id=str(pid), n_trials=int(len(y)), k=int(y.max()) + 1,
               per_class=np.bincount(y).tolist(),
               adjacent_same=float(np.mean(y[1:] == y[:-1])),            # y is in acquisition order
               adjacent_same_random=float(np.sum((np.bincount(y) / len(y)) ** 2)))
    for reg in REGIMES:
        dt = reg == 'detrend'
        out[reg] = score(F, y, idx, dt)
        out[reg + '_null'] = float(np.mean([score(F, yp, idx, dt) for yp in perms]))
    return out


# ------------------------------------------------------------------ per-dataset loaders
def int_a(p):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs = load(p)
    F = feats_bp(trials, fs)
    r = ti[:, 2].astype(float); idx = ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1)
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:      # the selection of r2
        return None
    o = np.argsort(idx[ok])
    F, idx, od = F[ok][o], idx[ok][o], od[ok][o]
    m = od < 3                                                 # odor trials only
    return evaluate('Int-A', sid, F[m], od[m], idx[m])


def int_b(sd, name):
    try:
        d = fqw2m_loader.load_subject(sd)
    except Exception:
        return None
    F = d['F']; mag = F.mean(1)
    R = {k: d[k].astype(float) for k in DIMS}
    keep = np.isfinite(F).all(1) & np.isfinite(mag) & np.isfinite(d['acq'])
    for v in R.values():
        keep &= np.isfinite(v)
    F, acq, odor = F[keep], d['acq'][keep], d['odor'][keep]
    R = {k: v[keep] for k, v in R.items()}
    if len(odor) < 40 or len(np.unique(odor)) < 4 or min(np.std(v) for v in R.values()) < 1e-9:
        return None                                            # the selection of fqw2m_multitarget
    o = np.argsort(acq)
    return evaluate(name, os.path.basename(sd), F[o], odor[o], acq[o].astype(float))


def kato_subject(s):
    _, X, y = kato.load_subject(s)
    return evaluate('Kato', s, X[KATO_WIN], y, np.arange(len(y), dtype=float))


def summarize(rows):
    res = {}
    for reg in REGIMES:
        a = np.array([r[reg] for r in rows]); n0 = np.array([r[reg + '_null'] for r in rows])
        d = a - n0
        boot = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
        res[reg] = dict(n=len(rows), score=float(a.mean()), null=float(n0.mean()),
                        corrected=float(d.mean()),
                        ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                        p_t=float(ttest_rel(a, n0).pvalue), p_wilcoxon=float(wilcoxon(a, n0).pvalue),
                        above=int((d > 0).sum()))
    return res


def main():
    jobs = []
    pa = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                key=lambda x: int(os.path.basename(os.path.dirname(x))))
    jobs += [('Int-A', delayed(int_a)(p)) for p in pa]
    jobs += [('Int-B2', delayed(int_b)(s, 'Int-B2')) for s in fqw2m_loader.list_subjects(2)]
    jobs += [('Int-B1', delayed(int_b)(s, 'Int-B1')) for s in fqw2m_loader.list_subjects(1)]
    jobs += [('Kato', delayed(kato_subject)(s)) for s in kato.list_subjects()]
    print(f"[r23: odor identity] within-participant classification, ridge alpha={ALPHA:g}, "
          f"5-fold stratified CV, {NNULL} matched nulls (labels permuted, full refit)\n", flush=True)
    R = Parallel(n_jobs=16)(j for _, j in jobs)
    by = {}
    for (name, _), r in zip(jobs, R):
        if r is not None:
            by.setdefault(name, []).append(r)
    out = {}
    print(f"  {'dataset':8s}{'n':>4s}{'k':>4s}{'trials':>8s}{'regime':>9s}{'bal. acc.':>11s}"
          f"{'null':>8s}{'chance':>8s}{'corrected (95% CI)':>27s}{'p (t / W)':>16s}{'above':>8s}")
    for name in ['Int-A', 'Int-B2', 'Int-B1', 'Kato']:
        rows = by.get(name, [])
        if not rows:
            print(f"  {name:8s} no usable participants"); continue
        k = rows[0]['k']; S = summarize(rows)
        tr = int(np.median([r['n_trials'] for r in rows]))
        for reg in REGIMES:
            s = S[reg]
            print(f"  {name:8s}{s['n']:>4d}{k:>4d}{tr:>8d}{reg:>9s}{s['score']:>11.3f}{s['null']:>8.3f}"
                  f"{1 / k:>8.3f}   {s['corrected']:>+7.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]"
                  f"   {s['p_t']:.3f} / {s['p_wilcoxon']:.3f}{s['above']:>5d}/{s['n']}")
        S['adjacent_same'] = float(np.mean([r['adjacent_same'] for r in rows]))
        S['adjacent_same_random'] = float(np.mean([r['adjacent_same_random'] for r in rows]))
        out[name] = dict(k=k, median_trials=tr, summary=S, participants=rows)
    json.dump(dict(alpha=ALPHA, nnull=NNULL, kato_window=KATO_WIN, results=out),
              open(os.path.join(OUT, 'r23_identity.json'), 'w'), indent=1)
    print("\n  adjacent trials that repeat an odorant (acquisition order), mean over participants:")
    for name, v in out.items():
        print(f"    {name:8s}{v['summary']['adjacent_same']:.3f}   (random order would give "
              f"{v['summary']['adjacent_same_random']:.3f})")
    print("\n  trials = median per participant; corrected = balanced accuracy minus the participant's own "
          "null mean; above = participants above their own null mean")
    print("\n[saved] rebuttal/r23_identity.json")


if __name__ == '__main__':
    main()
