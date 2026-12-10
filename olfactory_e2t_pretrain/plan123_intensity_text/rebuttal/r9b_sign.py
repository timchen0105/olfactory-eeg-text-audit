"""
Camera-ready analysis E2b — is the band signal shared across people, or person-specific in sign?
============================================================================================
r9 shows a per-person ridge on one gamma band (4 ROI features) recovers ~90% of the full model, while
the submitted paper's Discussion reported "no band reaches a quarter (best, beta, +0.019)".
That +0.019 is t7hj2_is_it_just_total_power.py's model-free score: ONE untrained, fixed-sign scalar
per band (log power averaged over the 4 ROIs). The two differ in what may vary by person.

Per band, same zero-shot in-fold-detrended within-held-out-odorant scoring as r9:
  fixed   : ROI-averaged band power, sign fixed (+) for everyone, no training
  ownsign : same scalar, sign learned from the person's OTHER odorants (+ air) = a 1-feature ridge
  4roi    : r9's per-person ridge on the band's 4 ROI features
  fixed_OBminusPC / ownsign_OBminusPC : the bulb-minus-piriform contrast instead of the average
If fixed ~ 0 but ownsign >> 0, the relation is stable within a person (it carries over to an unseen
odorant) but its sign differs between people -- a group model, which must pick one sign, cannot transfer.
Also: share of participants whose own sign (all trials) is positive; and across-person split-half
reliability of the person-level correlation (odd vs even trials), i.e. whether people really differ.
"""
import os, sys, glob, json, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR); sys.path.insert(0, OUT)
from scipy.stats import spearmanr, pearsonr, ttest_rel, ttest_1samp, binomtest
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp, _resid
from t7hj2_timefreq_features import load_tv, CODEMAP
from r9_roi_band import zs_raw, BN

NNULL = int(os.environ.get('NNULL', '200'))


def zs_scalar(s, r, od, idx, own):
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    acc = []
    for H in (0, 1, 2):
        te = od == H; tr = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)
        if te.sum() < 8 or tr.sum() < 20:
            continue
        M = np.column_stack([s, r]); M = M - Z @ np.linalg.lstsq(Z[tr], M[tr], rcond=None)[0]
        rho = spearmanr(M[te, 0], M[te, 1]).correlation
        if own:   # 1-feature ridge: prediction sign = sign of the training covariance
            rho *= np.sign(np.cov(M[tr, 0], M[tr, 1])[0, 1])
        acc.append(rho)
    return float(np.nanmean(acc)) if len(acc) >= 2 else np.nan


def within_odor_rho(s, r, od, idx, sel):
    s, r = _resid(s.astype(float), idx), _resid(r.astype(float), idx)
    v = [spearmanr(s[sel & (od == H)], r[sel & (od == H)]).correlation for H in (0, 1, 2)
         if (sel & (od == H)).sum() >= 5]
    return float(np.nanmean(v)) if len(v) >= 2 else np.nan


def run_subject(p):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    F = feats_bp(trials, fs)
    r, idx = ti[:, 2].astype(float), ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1)
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    o = np.argsort(idx[ok]); F, r, idx, od = F[ok][o], r[ok][o], idx[ok][o], od[ok][o]
    rng = np.random.default_rng(6000 + sid)
    perms = [rng.permutation(r) for _ in range(NNULL)]
    n = len(r); odd = (np.arange(n) % 2) == 1
    out = {}
    for b in range(6):
        cols = [b * 4 + k for k in range(4)]
        avg = F[:, cols].mean(1)
        con = F[:, cols[2:]].mean(1) - F[:, cols[:2]].mean(1)          # OB minus PC
        for nm, s in (('avg', avg), ('OBminusPC', con)):
            for own in (False, True):
                k = f"{'ownsign' if own else 'fixed'}|{nm}|{BN[b]}"
                out[k] = zs_scalar(s, r, od, idx, own)
                out['NULL|' + k] = float(np.nanmean([zs_scalar(s, rp, od, idx, own) for rp in perms]))
            out[f'rho_all|{nm}|{BN[b]}'] = within_odor_rho(s, r, od, idx, np.ones(n, bool))
            out[f'rho_odd|{nm}|{BN[b]}'] = within_odor_rho(s, r, od, idx, odd)
            out[f'rho_even|{nm}|{BN[b]}'] = within_odor_rho(s, r, od, idx, ~odd)
        out[f'4roi|{BN[b]}'] = zs_raw(F, r, od, idx, cols)
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[Rebuttal E2b: shared vs person-specific sign] Int-A | zs_detrend in-fold | {NNULL} nulls\n", flush=True)
    R = Parallel(n_jobs=18)(delayed(run_subject)(p) for p in subs)
    RES = {s: d for s, d in R if d}; SID = sorted(RES)
    g = lambda k: np.array([RES[s][k] for s in SID], float)
    summ = {}
    print(f"  n = {len(SID)}\n")
    print(f"{'band':12s}{'fixed sign':>16s}{'own sign':>16s}{'4-ROI ridge':>13s}{'% persons +':>13s}"
          f"{'split-half r':>15s}")
    for b in range(6):
        row = {}
        cells = []
        for v in ('fixed', 'ownsign'):
            k = f'{v}|avg|{BN[b]}'; x, nl = g(k), g('NULL|' + k); m = np.isfinite(x) & np.isfinite(nl)
            pv = ttest_rel(x[m], nl[m]).pvalue
            row[v] = dict(rho=float(np.nanmean(x)), null=float(np.nanmean(nl)), p=float(pv))
            cells.append(f"{np.nanmean(x):+.3f} (p {pv:.3f})")
        f4 = g(f'4roi|{BN[b]}')
        ra, ro, re = g(f'rho_all|avg|{BN[b]}'), g(f'rho_odd|avg|{BN[b]}'), g(f'rho_even|avg|{BN[b]}')
        pos = np.mean(ra[np.isfinite(ra)] > 0)
        m = np.isfinite(ro) & np.isfinite(re)
        sh = pearsonr(ro[m], re[m])
        row.update(roi4=float(np.nanmean(f4)), share_pos=float(pos), splithalf_r=float(sh[0]),
                   splithalf_p=float(sh[1]), n_pos=int(np.sum(ra > 0)))
        summ[BN[b]] = row
        print(f"{BN[b]:12s}{cells[0]:>16s}{cells[1]:>16s}{np.nanmean(f4):>+13.3f}{pos:>12.0%} "
              f"{sh[0]:>+8.2f} (p {sh[1]:.3f})")
    print("\n  bulb-minus-piriform contrast (1 feature)")
    for b in range(6):
        cells = []
        for v in ('fixed', 'ownsign'):
            k = f'{v}|OBminusPC|{BN[b]}'; x, nl = g(k), g('NULL|' + k); m = np.isfinite(x) & np.isfinite(nl)
            pv = ttest_rel(x[m], nl[m]).pvalue
            summ[BN[b]][f'{v}_OBminusPC'] = dict(rho=float(np.nanmean(x)), p=float(pv))
            cells.append(f"{np.nanmean(x):+.3f} (p {pv:.3f})")
        print(f"{BN[b]:12s}{cells[0]:>16s}{cells[1]:>16s}")
    # gamma combined: persons positive in BOTH gamma bands' own correlation
    lg, hg = g('rho_all|avg|low-gamma'), g('rho_all|avg|high-gamma')
    bt = binomtest(int(np.sum(lg > 0)), int(np.sum(np.isfinite(lg))), 0.5)
    print(f"\n  low-gamma: {int(np.sum(lg > 0))}/{int(np.sum(np.isfinite(lg)))} persons positive (binomial vs 50%: p = {bt.pvalue:.3f});"
          f" same sign in low and high gamma: {np.mean(np.sign(lg) == np.sign(hg)):.0%}")
    json.dump(dict(summary=summ, nnull=NNULL, per_subject={str(s): RES[s] for s in SID}),
              open(os.path.join(OUT, 'r9b_sign.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r9b_sign.json")


if __name__ == '__main__':
    main()
