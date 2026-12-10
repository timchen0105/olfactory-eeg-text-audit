"""
Camera-ready analysis A — does the Int-A intensity effect survive DELIVERED CONCENTRATION?
====================================================================================
Int-A is a 3-odorant x 2-concentration design. Leave-one-odorant-out holds out BOTH
concentrations of the test odorant, so scoring within the held-out odorant pools two physical
stimulus levels. An EEG read-out of delivered concentration would correlate with the rating
without tracking perception.

This script reuses the exact Table-2 estimator (t7hj2_table2_clean.py: per-split in-fold
detrending, ridge alpha=100, scoring within the held-out odorant, composite = partial out
broadband magnitude + a ridge cross-trained on the other rating) and ADDS:

  pE_conc   partial(pred, rating | concentration)                     concentration only
  pF_all    partial(pred, rating | magnitude, cross-model, conc)      composite + concentration
  wc_raw    Spearman within each concentration cell, averaged         within-cell scoring
  wc_comp   composite partial within each concentration cell, avg
  tr_pF     model TRAINED on ratings with odorant x concentration cell means removed,
            scored as pF_all                                          strictest
  conc_base Spearman(concentration, rating) in the held-out odorant   condition-only baseline
  pred_conc Spearman(pred, concentration)                             does EEG track delivery?

Two matched nulls, NNULL draws each:
  NULLx  target permuted across all trials            (the paper's Table-2 null)
  NULLw  target permuted WITHIN odorant x concentration cells (air = its own cell): keeps the
         concentration -> rating relation intact and breaks only the trial-level EEG link,
         i.e. the null of "EEG adds nothing beyond the delivered stimulus".

Nothing in the original scripts is modified; they are only imported.
"""
import os, sys, glob, json, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from scipy.stats import spearmanr, rankdata, ttest_rel, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp, ALPHA
from t7hj2_timefreq_features import load_tv, CODEMAP

NNULL = int(os.environ.get('NNULL', '200'))
MIN_TEST = 8
MIN_CELL = 6
HIGH = {8, 16, 32}          # source cluster_and_linear_model.m: 8/16/32 high, 1/2/4 low, 64 air
METRICS = ('raw', 'pB_mag', 'pC_model', 'pD_both', 'pE_conc', 'pF_all',
           'wc_raw', 'wc_comp', 'tr_pF', 'conc_base', 'pred_conc')


def partial(a, b, ctrl):
    """Byte-for-byte the helper used for Table 2."""
    ra, rb = rankdata(a), rankdata(b)
    Z = np.column_stack([np.ones_like(ra)] + [rankdata(c) for c in ctrl])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return spearmanr(res(ra), res(rb)).correlation


def cell(F, mag, y, aux, od, code, conc, idx, detrend):
    acc = {m: [] for m in METRICS}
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
        # strictest: remove odorant x concentration cell means from the TRAINING target
        yres = yy.copy()
        for c in np.unique(code[trn]):
            m = trn & (code == c)
            yres[m] = yy[m] - yy[m].mean()
        p_t = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, yres[trn]).predict(Zte)).ravel()

        yte, mte, cte = yy[te], mg[te], conc[te]
        acc['raw'].append(spearmanr(p_y, yte).correlation)
        acc['pB_mag'].append(partial(p_y, yte, [mte]))
        acc['pC_model'].append(partial(p_y, yte, [p_o]))
        acc['pD_both'].append(partial(p_y, yte, [mte, p_o]))
        acc['pE_conc'].append(partial(p_y, yte, [cte]))
        acc['pF_all'].append(partial(p_y, yte, [mte, p_o, cte]))
        acc['tr_pF'].append(partial(p_t, yte, [mte, p_o, cte]))
        acc['conc_base'].append(spearmanr(cte, yte).correlation)
        acc['pred_conc'].append(spearmanr(p_y, cte).correlation)
        wr, wcp = [], []
        for lvl in (0.0, 1.0):
            k = cte == lvl
            if k.sum() >= MIN_CELL:
                wr.append(spearmanr(p_y[k], yte[k]).correlation)
                wcp.append(partial(p_y[k], yte[k], [mte[k], p_o[k]]))
        acc['wc_raw'].append(np.nanmean(wr) if wr else np.nan)
        acc['wc_comp'].append(np.nanmean(wcp) if wcp else np.nan)
    if not acc['raw']:
        return None
    return {m: float(np.nanmean(v)) for m, v in acc.items()}


def perm_within(y, code, rng):
    yp = y.copy()
    for c in np.unique(code):
        k = np.where(code == c)[0]
        yp[k] = y[rng.permutation(k)]
    return yp


def run_subject(p):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    F = feats_bp(trials, fs)
    mag = F.mean(1)
    ri, rp, idx = ti[:, 2].astype(float), ti[:, 3].astype(float), ti[:, 1].astype(float)
    code = ti[:, 0].astype(int)
    od = np.array([CODEMAP.get(int(c), -1) for c in code])
    ok = (np.isfinite(ri) & np.isfinite(rp) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1))
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    o = np.argsort(idx[ok])
    F, mag, ri, rp, idx, od, code = (F[ok][o], mag[ok][o], ri[ok][o], rp[ok][o], idx[ok][o],
                                     od[ok][o], code[ok][o])
    conc = np.array([1.0 if c in HIGH else (np.nan if c == 64 else 0.0) for c in code])
    cells = {int(c): int((code == c).sum()) for c in np.unique(code)}

    rng = np.random.default_rng(20261027 + sid)
    out = {'_cells': cells}
    for reg, dt in (('zs', False), ('zs_detrend', True)):
        real = cell(F, mag, ri, rp, od, code, conc, idx, dt)
        if real is None:
            continue
        for m, v in real.items():
            out[f'{m}|{reg}'] = v
        nx = [cell(F, mag, rng.permutation(ri), rp, od, code, conc, idx, dt) for _ in range(NNULL)]
        nw = [cell(F, mag, perm_within(ri, code, rng), rp, od, code, conc, idx, dt)
              for _ in range(NNULL)]
        nx, nw = [x for x in nx if x], [x for x in nw if x]
        for m in real:
            out[f'NULLx|{m}|{reg}'] = float(np.nanmean([x[m] for x in nx]))
            out[f'NULLw|{m}|{reg}'] = float(np.nanmean([x[m] for x in nw]))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[Rebuttal A: concentration] Int-A | k=1 | in-fold detrend per split | "
          f"{NNULL} nulls x 2 schemes\n", flush=True)
    R = Parallel(n_jobs=18)(delayed(run_subject)(p) for p in subs)
    RES = {s: d for s, d in R if d}
    SID = sorted(RES)
    print(f"  n = {len(SID)} participants")
    cc = np.array([[RES[s]['_cells'].get(c, 0) for c in (1, 8, 2, 16, 4, 32, 64)] for s in SID])
    print("  trials per cell (median over participants)  "
          + "  ".join(f"{c}:{int(np.median(cc[:, j]))}" for j, c in enumerate((1, 8, 2, 16, 4, 32, 64))))
    print("  (1/2/4 = low concentration, 8/16/32 = high, 64 = air)\n")
    gc = lambda k: np.array([RES[s].get(k, np.nan) for s in SID], float)

    summary = {}
    for reg in ('zs', 'zs_detrend'):
        print(f"--- regime: {reg} ---")
        print(f"{'metric':11s}{'mean':>9s}{'NULLx':>9s}{'p_x(t)':>9s}{'NULLw':>9s}{'p_w(t)':>9s}"
              f"{'p_w(Wil)':>10s}{'n>0':>7s}")
        for m in METRICS:
            v, nx, nw = gc(f'{m}|{reg}'), gc(f'NULLx|{m}|{reg}'), gc(f'NULLw|{m}|{reg}')
            k = np.isfinite(v) & np.isfinite(nx) & np.isfinite(nw)
            px = float(ttest_rel(v[k], nx[k]).pvalue)
            pw = float(ttest_rel(v[k], nw[k]).pvalue)
            try:
                pwil = float(wilcoxon(v[k] - nw[k]).pvalue)
            except ValueError:
                pwil = float('nan')
            npos = int((v[k] > 0).sum())
            summary[f'{m}|{reg}'] = dict(mean=float(v[k].mean()), nullx=float(nx[k].mean()), p_x=px,
                                         nullw=float(nw[k].mean()), p_w=pw, p_w_wilcoxon=pwil,
                                         n=int(k.sum()), n_pos=npos)
            print(f"{m:11s}{v[k].mean():>+9.4f}{nx[k].mean():>+9.4f}{px:>9.4f}{nw[k].mean():>+9.4f}"
                  f"{pw:>9.4f}{pwil:>10.4f}{npos:>4d}/{int(k.sum())}")
        print()
    json.dump({'summary': summary, 'per_subject': {str(s): RES[s] for s in SID}, 'nnull': NNULL},
              open(os.path.join(OUT, 'r1_concentration.json'), 'w'), indent=1)
    print("[saved] rebuttal/r1_concentration.json")
    print("[check] raw/pB/pC/pD in zs_detrend must equal Table 2: +0.0786 +0.0756 +0.0620 +0.0644")


if __name__ == '__main__':
    main()
