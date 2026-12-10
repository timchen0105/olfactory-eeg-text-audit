"""
Does the paper's headline number survive IN-FOLD detrending?
============================================================
`t7hj2_pleasantness_specificity.py` -- the source of Table 2 -- detrends the features, the
magnitude covariate and BOTH ratings on the acquisition index using ALL of a subject's trials
(lines 112-114), and only afterwards splits leave-one-odorant-out. The quadratic trend is
therefore estimated with the held-out trials inside the fit. That is leakage, however mild, and
it sits on the path of the paper's headline values (+0.084 raw, +0.068 composite).

This script reruns the identical estimator with ONE change: the linear+quadratic acquisition
trend is fitted on the TRAINING trials only and then applied to both sides. Everything else --
ridge alpha, the leave-one-odorant-out splits, the partial() helper, the pseudo-trial code, the
within-block scoring -- is imported unchanged from the original module, so any difference is
attributable to the detrending discipline and nothing else.

Read: if the in-fold numbers match the published ones, the leakage is cosmetic and the paper
stands as written (we then say so explicitly in the Method). If they drop materially, the
headline must be restated with the in-fold value.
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
import numpy as np
from scipy.stats import ttest_1samp
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp, _resid
from t7hj2_timefreq_features import load_tv   # returns tvec, which the Plan-3 loader drops
from t7hj2_timefreq_features import CODEMAP
from t7hj2_pleasantness_specificity import run_cell, KS

REGIME = 'zs_detrend'


def resid_infold(v, t, trn):
    """Fit the linear+quadratic trend on `trn` ONLY, then residualise the whole vector."""
    Z = np.vstack([np.ones_like(t), t, t ** 2]).T
    beta = np.linalg.lstsq(Z[trn], v[trn], rcond=None)[0]
    return v - Z @ beta


def run_subject(p, infold):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    # POSTONLY=1 restricts the periodogram to t >= 0. The t7hj2 epoch is -1.0..+3.85 s, so the
    # published feature carries ~20% pre-stimulus baseline; fqw2m's carries 48%, where the same
    # switch moves the composite materially. This tests whether the Int-A headline depends on it.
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

    out = {}
    for tname, y_raw, aux_raw in (('intensity', ri, rp), ('pleasantness', rp, ri)):
        for k in KS:
            if not infold:
                # ---- AS PUBLISHED: detrend once, using every trial, then split.
                Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
                got = run_cell(Fx, _resid(mag, idx), _resid(y_raw, idx), _resid(aux_raw, idx),
                               od, k, REGIME)
                if got:
                    for m, v in got.items():
                        out[f'{tname}|{m}|k{k}'] = v
            else:
                # ---- IN-FOLD: one held-out odorant at a time, trend fitted on the rest.
                acc = {}
                for H in (0, 1, 2):
                    trn = np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3)
                    if trn.sum() < 20 or (od == H).sum() < 8:
                        continue
                    Fx = np.column_stack([resid_infold(F[:, j], idx, trn) for j in range(F.shape[1])])
                    got = run_cell(Fx, resid_infold(mag, idx, trn),
                                   resid_infold(y_raw, idx, trn),
                                   resid_infold(aux_raw, idx, trn),
                                   od, k, REGIME)
                    if got:
                        for m, v in got.items():
                            acc.setdefault(m, []).append(v)
                for m, vs in acc.items():
                    out[f'{tname}|{m}|k{k}'] = float(np.nanmean(vs))
    return sid, out


def collect(infold, subs):
    R = Parallel(n_jobs=16)(delayed(run_subject)(p, infold) for p in subs)
    R = [(s, d) for s, d in R if d]
    RES = {s: d for s, d in R}
    return RES, [s for s, _ in R]


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print("[in-fold detrend check] regime = zs_detrend, k = 1 is the paper's cell\n", flush=True)

    out = {}
    for label, infold in (('AS PUBLISHED (detrend on all trials)', False),
                          ('IN-FOLD (trend fitted on training odorants only)', True)):
        RES, SID = collect(infold, subs)
        print(f"=== {label} ===   n = {len(SID)}")
        print(f"{'target':14s}{'raw':>10s}{'|mag':>10s}{'|xmodel':>10s}{'COMPOSITE':>12s}{'p':>10s}")
        for tname in ('intensity', 'pleasantness'):
            row = {}
            for m, lab in (('raw', 'raw'), ('pB_mag', '|mag'),
                           ('pC_model', '|xmodel'), ('pD_both', 'COMPOSITE')):
                v = np.array([RES[s][f'{tname}|{m}|k1'] for s in SID
                              if f'{tname}|{m}|k1' in RES[s]], float)
                v = v[np.isfinite(v)]
                row[m] = (float(np.mean(v)), float(ttest_1samp(v, 0).pvalue), len(v))
            print(f"{tname:14s}{row['raw'][0]:>+10.4f}{row['pB_mag'][0]:>+10.4f}"
                  f"{row['pC_model'][0]:>+10.4f}{row['pD_both'][0]:>+12.4f}"
                  f"{row['pD_both'][1]:>10.4f}")
            out[f'{label}|{tname}'] = {m: row[m] for m in row}
        print(flush=True)

    a = out['AS PUBLISHED (detrend on all trials)|intensity']['pD_both'][0]
    b = out['IN-FOLD (trend fitted on training odorants only)|intensity']['pD_both'][0]
    print("================ VERDICT ================")
    print(f"  intensity composite:  published {a:+.4f}  ->  in-fold {b:+.4f}   "
          f"(change {b - a:+.4f}, {100 * (b - a) / abs(a):+.1f}%)")
    print("  The paper prints +0.068. If in-fold lands within rounding of it, the leakage is")
    print("  cosmetic and should simply be disclosed; if it drops, the headline must be restated.")
    json.dump(out, open(os.path.join(SCR, 't7hj2_infold_detrend_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
