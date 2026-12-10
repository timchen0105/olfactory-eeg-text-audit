"""
Does the INDEPENDENT REPLICATION survive in-fold detrending?
===========================================================
Companion to `t7hj2_infold_detrend_check.py`, which showed the same leak costs the Int-A
headline 1.8%. `fqw2m_multitarget.py:69-72` has the identical convention: features, magnitude
and all three ratings are residualised on the acquisition index using ALL of a subject's trials,
and only then split leave-one-odorant-out. The quadratic trend is fitted with held-out trials
inside it.

The paper's replication claim rests on the exp_2 zs_detrend intensity composite (+0.059,
p=2e-4). This rerun fits the trend on the TRAINING odorants only and applies it to both sides.
Everything else -- ridge alpha, splits, the partial() helper, the within-block averaging -- is
imported unchanged from the original module, so any difference is the detrending discipline alone.

Read: a shift of the same ~2% order means the replication stands and we simply report the in-fold
number, matching what we now do for Int-A. A larger shift means the replication must be restated.
"""
import os, sys, json, warnings, numpy as np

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
from scipy.stats import spearmanr, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
import fqw2m_multitarget as M
from fqw2m_multitarget import list_subjects  # noqa: F401
from t7hj2_intensity_text import quantize

DIMS = M.DIMS
ALPHA = M.ALPHA


def resid_infold(v, t, trn):
    Z = np.vstack([np.ones_like(t), t, t ** 2]).T
    beta = np.linalg.lstsq(Z[trn], v[trn], rcond=None)[0]
    return v - Z @ beta


def zs_detrend_cell(F, mag, R, odor, acq, E, axes, infold):
    """zs_detrend only. infold=False reproduces the published convention exactly."""
    acc = {}
    if not infold:
        F = np.column_stack([M._resid(F[:, j], acq) for j in range(F.shape[1])])
        R = {d: M._resid(R[d], acq) for d in R}
        mag = M._resid(mag, acq)
    for o in np.unique(odor):
        trn, te = odor != o, odor == o
        if trn.sum() < 20 or te.sum() < 8:
            continue
        if infold:
            Fx = np.column_stack([resid_infold(F[:, j], acq, trn) for j in range(F.shape[1])])
            Rx = {d: resid_infold(R[d], acq, trn) for d in R}
            mg = resid_infold(mag, acq, trn)
        else:
            Fx, Rx, mg = F, R, mag
        sc = StandardScaler().fit(Fx[trn])
        Ztr, Zte = sc.transform(Fx[trn]), sc.transform(Fx[te])
        preds = {d: np.asarray(Ridge(alpha=ALPHA).fit(Ztr, Rx[d][trn]).predict(Zte)).ravel()
                 for d in DIMS}
        for d in DIMS:
            y = Rx[d][te]
            others = [q for q in DIMS if q != d]
            acc.setdefault(f'{d}|raw', []).append(spearmanr(preds[d], y).correlation)
            acc.setdefault(f'{d}|mag', []).append(M.partial(preds[d], y, [mg[te]]))
            acc.setdefault(f'{d}|all', []).append(
                M.partial(preds[d], y, [mg[te]] + [preds[q] for q in others]))
    return {k: float(np.nanmean(v)) for k, v in acc.items()} if acc else None


def run_subject(sd, E, axes, infold):
    """Preprocessing replicated EXACTLY from fqw2m_multitarget.run_subject: ratings contain NaN
    and all three dimensions must be finite on the SAME trials, because the cross-model partials
    need every dimension's prediction on one shared trial set. Omitting this filter silently
    dropped 19 of 20 subjects on the first attempt."""
    try:
        d = M.load_subject(sd)
    except Exception:
        return os.path.basename(sd), None
    F = d['F']; mag = F.mean(1)
    R = {k: d[k].astype(float) for k in DIMS}
    keep = np.isfinite(F).all(1) & np.isfinite(mag) & np.isfinite(d['acq'])
    for v in R.values():
        keep &= np.isfinite(v)
    F, mag, acq, odor = F[keep], mag[keep], d['acq'][keep], d['odor'][keep]
    R = {k: v[keep] for k, v in R.items()}
    if len(odor) < 40 or len(np.unique(odor)) < 4 or min(np.std(v) for v in R.values()) < 1e-9:
        return os.path.basename(sd), None
    o = np.argsort(acq)
    F, mag, acq, odor = F[o], mag[o], acq[o], odor[o]
    R = {k: v[o] for k, v in R.items()}
    return os.path.basename(sd), zs_detrend_cell(F, mag, R, odor, acq, E, axes, infold)


def main():
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E, axes = {}, {}
    for d in DIMS:
        Ed = enc.encode(M.LADDERS[d], normalize_embeddings=True).astype(np.float64)
        E[d] = Ed
        ax = Ed[-1] - Ed[0]; axes[d] = ax / np.linalg.norm(ax)

    subs = M.list_subjects(int(os.environ.get('FQEXP', '2')))
    print(f"[fqw2m in-fold detrend check] exp_2, zs_detrend, {len(subs)} subject entries\n", flush=True)

    out = {}
    for label, infold in (('AS PUBLISHED', False), ('IN-FOLD', True)):
        R = Parallel(n_jobs=16)(delayed(run_subject)(sd, E, axes, infold) for sd in subs)
        RES = {s: o for s, o in R if o}
        print(f"=== {label} ===   n = {len(RES)}")
        print(f"{'dim':14s}{'raw':>10s}{'|mag':>10s}{'COMPOSITE':>12s}{'p':>10s}")
        for d in DIMS:
            row = {}
            for m in ('raw', 'mag', 'all'):
                v = np.array([RES[s][f'{d}|{m}'] for s in RES if f'{d}|{m}' in RES[s]], float)
                v = v[np.isfinite(v)]
                row[m] = (float(np.mean(v)), float(ttest_1samp(v, 0).pvalue) if len(v) > 2 else np.nan)
            print(f"{d:14s}{row['raw'][0]:>+10.4f}{row['mag'][0]:>+10.4f}"
                  f"{row['all'][0]:>+12.4f}{row['all'][1]:>10.4f}")
            out[f'{label}|{d}'] = row
        print(flush=True)

    a = out['AS PUBLISHED|intensity']['all'][0]
    b = out['IN-FOLD|intensity']['all'][0]
    print("================ VERDICT ================")
    print(f"  intensity composite:  published {a:+.4f}  ->  in-fold {b:+.4f}  "
          f"({100 * (b - a) / abs(a):+.1f}%)")
    print("  The paper prints +0.059 for the replication.")
    json.dump(out, open(os.path.join(SCR, 'fqw2m_infold_detrend_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
