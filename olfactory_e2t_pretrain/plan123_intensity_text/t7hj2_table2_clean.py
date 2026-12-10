"""
The definitive Table-2 computation: per-split in-fold detrending AND a matched permutation null.
================================================================================================
Two independent defects were confirmed in `t7hj2_pleasantness_specificity.py`, the source of the
paper's Table 2:

  (1) the acquisition trend is fitted on ALL of a subject's trials before the leave-one-odorant-out
      split, so held-out trials are inside the trend fit;
  (2) every p-value is `ttest_1samp(v, 0)` -- there is no permutation null anywhere in the file --
      but a leave-one-out partial does not have a floor at exactly zero.

Both were patched separately, and each patch was measured on its own. They cannot simply be
combined: my first in-fold check detrended once per held-out odorant and then called `run_cell`,
which internally re-runs ALL THREE splits, so each split was computed three times under three
different detrendings and averaged. That is a blend, not the in-fold estimator.

This script implements the estimator directly and correctly:
  for each held-out odorant H:
      fit the linear+quadratic acquisition trend on the TRAINING trials of H only
      residualise features, magnitude and both ratings with that fit
      fit ridge on train, predict test, score the partials WITHIN the held-out block
  average over H
and repeats the whole thing NNULL times with the target permuted across trials (features and
covariates untouched) to obtain the matched null.

k = 1 only: that is the cell the paper reports, and it is the only one where the pseudo-trial
machinery is inactive and the partials are exact.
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
from scipy.stats import spearmanr, rankdata, ttest_rel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp, ALPHA
from t7hj2_timefreq_features import load_tv, CODEMAP

NNULL = int(os.environ.get('NNULL', '20'))
MIN_TEST = 8


def partial(a, b, ctrl):
    """Byte-for-byte the helper in t7hj2_pleasantness_specificity.py."""
    ra, rb = rankdata(a), rankdata(b)
    Z = np.column_stack([np.ones_like(ra)] + [rankdata(c) for c in ctrl])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return spearmanr(res(ra), res(rb)).correlation


def cell(F, mag, y, aux, od, idx, detrend):
    """One target, averaged over the three held-out odorants. Detrend fitted per split."""
    acc = {m: [] for m in ('raw', 'pB_mag', 'pC_model', 'pD_both')}
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    for H in (0, 1, 2):
        trn = np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3)
        te = od == H
        if trn.sum() < 20 or te.sum() < MIN_TEST:
            continue
        if detrend:
            rin = lambda v: v - Z @ np.linalg.lstsq(Z[trn], v[trn], rcond=None)[0]
            Fx = np.column_stack([rin(F[:, j]) for j in range(F.shape[1])])
            mg, yy, ax = rin(mag), rin(y), rin(aux)
        else:
            Fx, mg, yy, ax = F, mag, y, aux
        sc = StandardScaler().fit(Fx[trn])
        Ztr, Zte = sc.transform(Fx[trn]), sc.transform(Fx[te])
        p_y = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, yy[trn]).predict(Zte)).ravel()
        p_o = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, ax[trn]).predict(Zte)).ravel()
        yte, mte = yy[te], mg[te]
        acc['raw'].append(spearmanr(p_y, yte).correlation)
        acc['pB_mag'].append(partial(p_y, yte, [mte]))
        acc['pC_model'].append(partial(p_y, yte, [p_o]))
        acc['pD_both'].append(partial(p_y, yte, [mte, p_o]))
    if not acc['raw']:
        return None
    return {m: float(np.nanmean(v)) for m, v in acc.items()}


def run_subject(p):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    if os.environ.get('POSTONLY', '0') == '1':
        ip = np.where(tvec >= 0)[0]
        F = feats_bp([x[:, ip] for x in trials], fs)
    else:
        F = feats_bp(trials, fs)
    mag = F.mean(1)
    ri, rp, idx = ti[:, 2].astype(float), ti[:, 3].astype(float), ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = (np.isfinite(ri) & np.isfinite(rp) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1))
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    o = np.argsort(idx[ok])
    F, mag, ri, rp, idx, od = F[ok][o], mag[ok][o], ri[ok][o], rp[ok][o], idx[ok][o], od[ok][o]

    rng = np.random.default_rng(20260728 + sid)
    out = {}
    for tname, y, aux in (('intensity', ri, rp), ('pleasantness', rp, ri)):
        for reg, dt in (('zs', False), ('zs_detrend', True)):
            real = cell(F, mag, y, aux, od, idx, dt)
            if real is None:
                continue
            for m, v in real.items():
                out[f'{tname}|{m}|{reg}'] = v
            nulls = [cell(F, mag, rng.permutation(y), aux, od, idx, dt) for _ in range(NNULL)]
            nulls = [x for x in nulls if x]
            for m in real:
                out[f'NULL|{tname}|{m}|{reg}'] = float(np.nanmean([x[m] for x in nulls]))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    tag = 'POST-ONLY' if os.environ.get('POSTONLY') == '1' else 'WHOLE-EPOCH'
    print(f"[Table 2, clean] k=1 | per-split in-fold detrend | {NNULL} matched nulls | {tag}\n",
          flush=True)
    R = Parallel(n_jobs=16)(delayed(run_subject)(p) for p in subs)
    RES = {s: d for s, d in R if d}
    SID = sorted(RES)
    print(f"  n = {len(SID)}\n")
    gc = lambda k: np.array([RES[s][k] for s in SID if k in RES[s]], float)

    out = {}
    print(f"{'target':13s}{'regime':12s}{'raw':>9s}{'|mag':>9s}{'|xmodel':>10s}"
          f"{'COMPOSITE':>12s}{'null':>9s}{'p':>9s}")
    for t in ('intensity', 'pleasantness'):
        for reg in ('zs', 'zs_detrend'):
            row = {}
            for m in ('raw', 'pB_mag', 'pC_model', 'pD_both'):
                v, nl = gc(f'{t}|{m}|{reg}'), gc(f'NULL|{t}|{m}|{reg}')
                keep = np.isfinite(v) & np.isfinite(nl)
                row[m] = (float(np.nanmean(v[keep])), float(np.nanmean(nl[keep])),
                          float(ttest_rel(v[keep], nl[keep]).pvalue) if keep.sum() > 2 else np.nan)
            print(f"{t[:12]:13s}{reg:12s}{row['raw'][0]:>+9.4f}{row['pB_mag'][0]:>+9.4f}"
                  f"{row['pC_model'][0]:>+10.4f}{row['pD_both'][0]:>+12.4f}"
                  f"{row['pD_both'][1]:>+9.4f}{row['pD_both'][2]:>9.4f}")
            out[f'{t}|{reg}'] = row
    json.dump(out, open(os.path.join(SCR, f't7hj2_table2_clean_{tag}.json'), 'w'), indent=1)
    print(f"\n[saved] t7hj2_table2_clean_{tag}.json")
    print("[read] These are the numbers Table 2 should print: in-fold detrended, scored within the")
    print("       held-out odorant, and tested against a matched permutation null rather than zero.")


if __name__ == '__main__':
    main()
