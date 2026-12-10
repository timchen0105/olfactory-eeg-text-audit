"""
Is t7hj2 PLEASANTNESS a genuinely separate neural axis, or does it ride on response MAGNITUDE?
=============================================================================================
The multi-target sweep produced a surprise: in the strictest regime (zero-shot to an unseen odorant +
detrend) pleasantness matches or beats intensity (k=1 rho +0.080 vs +0.084; k=4 +0.135 vs +0.099), its
partial-out-intensity survives at every k, and that partial RISES monotonically with averaging
(+0.059 -> +0.072 -> +0.097 -> +0.102 -> +0.237). The enabling fact is that in t7hj2 the two ratings are
essentially UNCORRELATED (within-subject Spearman = -0.037), unlike Kato where unpleasant == intense and
that coupling manufactured the whole "valence" result via the Cyc outlier.

But the project's standing conclusion is that the only reliable neural geometry is RESPONSE MAGNITUDE
(amp-RSA at noise ceiling, semantics 0.00). Partialling out the intensity RATING does not rule that out:
pleasantness could ride on arousal/magnitude in the EEG that the intensity rating fails to capture. So
three progressively harsher specificity controls, all at every averaging level:

  A. | intensity RATING          (already run; reproduced here as the reference)
  B. | BROADBAND MAGNITUDE       partial out the trial's mean log band-power, i.e. overall response size
  C. | the INTENSITY MODEL'S OWN PREDICTION   ★ the sharpest one. Train a second ridge on intensity,
       then ask whether the pleasantness model's prediction still explains pleasantness AFTER removing
       everything the intensity-trained model extracted from the same EEG. If C survives, pleasantness
       is carried by neural variance that the intensity axis does not contain -- a genuinely separate
       axis. If C collapses, "pleasantness" is a relabelling of the magnitude/intensity code.
  D. | BOTH B and C together     the strictest composite.

Also reported: the reverse direction (does intensity survive | pleasantness-model prediction?), because
if both survive each other the two axes are separable, whereas if only one survives that one is primary.
Pseudo-trial averaging follows the same rules as before (formed within train/test of each fold, sorted on
the target under test); pseudo-trial rho is inflated by construction so only the CONTRASTS matter here.
"""
import os, glob, json, warnings, numpy as np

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
import sys
SCR = SCRIPT_DIR
sys.path.insert(0, SCR)
from t7hj2_intensity_text import load, feats_bp, _resid
from t7hj2_timefreq_features import CODEMAP, D
from scipy.stats import spearmanr, rankdata, ttest_1samp, ttest_rel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

ALPHA = 100.0
KS = [1, 2, 3, 4, 6]
MIN_TEST = 6
REGIMES = ['zs', 'zs_detrend']
NNULL = int(os.environ.get('NNULL', '10'))   # matched permutation nulls per cell              # the two regimes where the effect lives


def partial(a, b, ctrl):
    """rho(a, b | ctrl...) on ranks; ctrl is a list of covariates."""
    ra, rb = rankdata(a), rankdata(b)
    Z = np.column_stack([np.ones_like(ra)] + [rankdata(c) for c in ctrl])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return spearmanr(res(ra), res(rb)).correlation


def pseudo3(X, y, a1, a2, k):
    if k == 1:
        return X, y, a1, a2
    o = np.argsort(y)
    Xs, ys, A1, A2 = X[o], y[o], a1[o], a2[o]
    n = len(ys) // k
    if n < 3:
        return None, None, None, None
    f = lambda v: np.array([v[i * k:(i + 1) * k].mean() for i in range(n)])
    return np.stack([Xs[i * k:(i + 1) * k].mean(0) for i in range(n)]), f(ys), f(A1), f(A2)


def run_cell(F, mag, y, aux, od, k, regime):
    """y = target under test, aux = the other rating. Returns the four partials + raw."""
    splits = [(np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3), od == H) for H in (0, 1, 2)]
    acc = {m: [] for m in ('raw', 'pA_rating', 'pB_mag', 'pC_model', 'pD_both', 'other_raw')}
    for trn, te in splits:
        if trn.sum() < 20 or te.sum() < 8:
            continue
        Xtr, ytr, atr, mtr = pseudo3(F[trn], y[trn], aux[trn], mag[trn], k)
        Xte, yte, ate, mte = pseudo3(F[te], y[te], aux[te], mag[te], k)
        if Xtr is None or Xte is None or len(yte) < MIN_TEST or len(ytr) < 15:
            continue
        sc = StandardScaler().fit(Xtr)
        Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
        p_y = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, ytr.astype(float)).predict(Zte)).ravel()
        p_o = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, atr.astype(float)).predict(Zte)).ravel()
        acc['raw'].append(spearmanr(p_y, yte).correlation)
        acc['other_raw'].append(spearmanr(p_o, ate).correlation)
        acc['pA_rating'].append(partial(p_y, yte, [ate]))
        acc['pB_mag'].append(partial(p_y, yte, [mte]))
        acc['pC_model'].append(partial(p_y, yte, [p_o]))
        acc['pD_both'].append(partial(p_y, yte, [mte, p_o]))
    if len(acc['raw']) < 2:
        return None
    return {m: float(np.nanmean(v)) for m, v in acc.items()}


def run_subject(p):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs = load(p)
    # POSTONLY=1 restricts the periodogram to t >= 0. The epoch is -1.0..+3.85 s at 512 Hz, so the
    # default feature carries ~20% pre-stimulus baseline. Table 4 shows the pre-stimulus window
    # alone is a clean null here, but the switch is offered so the choice is auditable.
    if os.environ.get('POSTONLY', '0') == '1':
        npre = int(round(1.0 * fs))
        F = feats_bp([x[:, npre:] for x in trials], fs)
    else:
        F = feats_bp(trials, fs)
    mag = F.mean(1)                                     # mean log band-power = overall response size
    ri = ti[:, 2].astype(float); rp = ti[:, 3].astype(float); idx = ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = (np.isfinite(ri) & np.isfinite(rp) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1))
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    o = np.argsort(idx[ok])
    F, mag, ri, rp, idx, od = F[ok][o], mag[ok][o], ri[ok][o], rp[ok][o], idx[ok][o], od[ok][o]
    out = {}
    for regime in REGIMES:
        Fx, mg, a, b = F, mag, ri, rp
        if regime.endswith('detrend'):
            Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
            mg = _resid(mag, idx); a = _resid(ri, idx); b = _resid(rp, idx)
        for tname, y, aux in (('pleasantness', b, a), ('intensity', a, b)):
            for k in KS:
                got = run_cell(Fx, mg, y, aux, od, k, regime)
                if got:
                    for m, v in got.items():
                        out[f'{tname}|{m}|k{k}|{regime}'] = v
                # MATCHED PERMUTATION NULL. The original tested every statistic against ZERO,
                # which is the wrong floor: a leave-one-odorant-out partial has a negative
                # complement-mean floor, not a floor at 0. Permuting the target across trials
                # while leaving the features and the covariates untouched gives the right one.
                if NNULL:
                    rngN = np.random.default_rng(20260728 + sid * 97 + k)
                    acc = {}
                    for _ in range(NNULL):
                        gn = run_cell(Fx, mg, rngN.permutation(y), aux, od, k, regime)
                        if gn:
                            for m, v in gn.items():
                                acc.setdefault(m, []).append(v)
                    for m, vs in acc.items():
                        out[f'NULL|{tname}|{m}|k{k}|{regime}'] = float(np.nanmean(vs))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[t7hj2 pleasantness specificity] {len(subs)} subject files | k = {KS} | "
          f"regimes {REGIMES}\n", flush=True)
    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    print(f"\n  usable subjects: {len(SID)}")

    def gc(key):
        v = np.array([RES[s][key] for s in SID if key in RES[s]], float)
        return v[np.isfinite(v)]

    summary = {}
    for tname in ('pleasantness', 'intensity'):
        for regime in REGIMES:
            print("\n" + "=" * 112)
            print(f"  TARGET = {tname}   |   regime = {regime}")
            print("=" * 112)
            print(f"{'k':>4s}{'raw':>10s} | {'A: |rating':>12s}{'p':>8s} | {'B: |magnitude':>15s}{'p':>8s}"
                  f" | {'C: |other MODEL':>17s}{'p':>8s} | {'D: |both':>11s}{'p':>8s}")
            for k in KS:
                r = gc(f'{tname}|raw|k{k}|{regime}')
                if not len(r):
                    continue
                cells = {}
                for m in ('pA_rating', 'pB_mag', 'pC_model', 'pD_both'):
                    v = gc(f'{tname}|{m}|k{k}|{regime}')
                    nl = gc(f'NULL|{tname}|{m}|k{k}|{regime}')
                    # Test against the MATCHED permutation null when we have one; the old
                    # ttest_1samp(v, 0) assumed a floor of exactly zero, which a leave-one-out
                    # partial does not have.
                    if len(nl) == len(v) and len(v) > 2:
                        cells[m] = (v.mean(), ttest_rel(v, nl).pvalue, nl.mean())
                    else:
                        cells[m] = (v.mean(), ttest_1samp(v, 0).pvalue if len(v) > 2 else np.nan, 0.0)
                print(f"{k:>4d}{r.mean():>+10.3f} | {cells['pA_rating'][0]:>+12.3f}"
                      f"{cells['pA_rating'][1]:>8.4f} | {cells['pB_mag'][0]:>+15.3f}"
                      f"{cells['pB_mag'][1]:>8.4f} | {cells['pC_model'][0]:>+17.3f}"
                      f"{cells['pC_model'][1]:>8.4f} | {cells['pD_both'][0]:>+11.3f}"
                      f"{cells['pD_both'][1]:>8.4f}")
                summary.setdefault(tname, {}).setdefault(regime, {})[f'k{k}'] = dict(
                    raw=float(r.mean()),
                    **{m: dict(rho=float(cells[m][0]), p=float(cells[m][1])) for m in cells})

    print("\n" + "=" * 112)
    print("  ★ SEPARABILITY — do the two axes survive EACH OTHER'S model? (control C, strictest regime)")
    print("=" * 112)
    print(f"{'k':>4s}{'ple | int-model':>18s}{'p':>9s}{'int | ple-model':>18s}{'p':>9s}{'verdict':>34s}")
    for k in KS:
        a = summary.get('pleasantness', {}).get('zs_detrend', {}).get(f'k{k}')
        b = summary.get('intensity', {}).get('zs_detrend', {}).get(f'k{k}')
        if not a or not b:
            continue
        pa, pb = a['pC_model'], b['pC_model']
        both = pa['p'] < .05 and pb['p'] < .05
        v = ('SEPARABLE (both survive)' if both else
             ('only pleasantness survives' if pa['p'] < .05 else
              ('only intensity survives' if pb['p'] < .05 else 'neither survives')))
        print(f"{k:>4d}{pa['rho']:>+18.3f}{pa['p']:>9.4f}{pb['rho']:>+18.3f}{pb['p']:>9.4f}{v:>34s}")
    json.dump(dict(n_subjects=len(SID), ks=KS, summary=summary),
              open(os.path.join(SCR, 't7hj2_pleasantness_specificity.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_pleasantness_specificity.json")
    print("[read] Control C is the one that matters. If pleasantness survives partialling out the "
          "INTENSITY MODEL'S OWN PREDICTION, it is carried by neural variance the intensity axis does "
          "not contain, and t7hj2 has TWO separable alignable axes -- which would overturn the "
          "project's standing 'intensity is the only alignable axis' conclusion. If C collapses while A "
          "survived, then partialling the RATING was too weak a control and pleasantness is a "
          "relabelling of the same magnitude code.")


if __name__ == '__main__':
    main()
