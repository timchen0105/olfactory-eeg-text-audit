"""
Camera-ready analysis r11 — concentration-stratified results and per-participant null spread (Int-A)
==================================================================================================
Adds concentration-stratified results and the per-participant null spread for forest plots.
`r1_concentration.py` scored the composite inside odorant x concentration cells but averaged the
low- and high-concentration cells together (`wc_raw`, `wc_comp`) and stored only the MEAN of each
participant's 200-draw null.

This script re-runs the exact r1 estimator (zs_detrend regime: in-fold detrending, ridge
alpha = 100, leave-one-odorant-out, scoring within the held-out odorant) and replays r1's random
number stream draw for draw, so every real value and every null mean reproduces r1 exactly.
It adds:

  wc_raw_low / wc_raw_high     Spearman inside the low- / high-concentration cell, averaged
                               over the three held-out odorants
  wc_comp_low / wc_comp_high   the composite partial (magnitude + cross-model) inside that cell
  NULLx spread of pD_both      SD and 2.5/97.5 percentiles of the participant's 200-draw
                               across-trial null of the Table-2 composite (forest-plot bars)

Nothing in r1 is modified; it is only imported.
"""
import os, sys, glob, json, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
sys.path.insert(0, OUT)
from scipy.stats import spearmanr, ttest_rel, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp, ALPHA
from t7hj2_timefreq_features import load_tv, CODEMAP
import r1_concentration as R1

NNULL = R1.NNULL
STRAT = ('wc_raw_low', 'wc_raw_high', 'wc_comp_low', 'wc_comp_high')
KEEP = ('pD_both', 'wc_raw', 'wc_comp') + STRAT


def cell(F, mag, y, aux, od, code, conc, idx, detrend):
    """r1_concentration.cell restricted to the metrics used here, plus the per-level split."""
    acc = {m: [] for m in KEEP}
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    for H in (0, 1, 2):
        trn = np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3)
        te = od == H
        if trn.sum() < 20 or te.sum() < R1.MIN_TEST:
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
        yte, mte, cte = yy[te], mg[te], conc[te]
        acc['pD_both'].append(R1.partial(p_y, yte, [mte, p_o]))
        wr, wcp = [], []
        for lvl, tag in ((0.0, 'low'), (1.0, 'high')):
            k = cte == lvl
            if k.sum() >= R1.MIN_CELL:
                r = spearmanr(p_y[k], yte[k]).correlation
                c = R1.partial(p_y[k], yte[k], [mte[k], p_o[k]])
                wr.append(r); wcp.append(c)
                acc[f'wc_raw_{tag}'].append(r)
                acc[f'wc_comp_{tag}'].append(c)
        acc['wc_raw'].append(np.nanmean(wr) if wr else np.nan)
        acc['wc_comp'].append(np.nanmean(wcp) if wcp else np.nan)
    if not acc['pD_both']:
        return None
    return {m: (float(np.nanmean(v)) if len(v) else np.nan) for m, v in acc.items()}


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
    conc = np.array([1.0 if c in R1.HIGH else (np.nan if c == 64 else 0.0) for c in code])

    # Replay r1's random stream: the 'zs' regime consumed NNULL across-trial permutations and
    # NNULL within-cell permutations before 'zs_detrend' drew its own.
    rng = np.random.default_rng(20261027 + sid)
    if R1.cell(F, mag, ri, rp, od, code, conc, idx, False) is not None:
        for _ in range(NNULL):
            rng.permutation(ri)
        for _ in range(NNULL):
            R1.perm_within(ri, code, rng)

    real = cell(F, mag, ri, rp, od, code, conc, idx, True)
    if real is None:
        return sid, None
    nx = [cell(F, mag, rng.permutation(ri), rp, od, code, conc, idx, True) for _ in range(NNULL)]
    nw = [cell(F, mag, R1.perm_within(ri, code, rng), rp, od, code, conc, idx, True)
          for _ in range(NNULL)]
    nx, nw = [x for x in nx if x], [x for x in nw if x]
    out = dict(real)
    for m in KEEP:
        out[f'NULLx|{m}'] = float(np.nanmean([x[m] for x in nx]))
        out[f'NULLw|{m}'] = float(np.nanmean([x[m] for x in nw]))
    comp_null = np.array([x['pD_both'] for x in nx], float)
    out['NULLx_sd|pD_both'] = float(np.nanstd(comp_null, ddof=1))
    out['NULLx_q025|pD_both'] = float(np.nanpercentile(comp_null, 2.5))
    out['NULLx_q975|pD_both'] = float(np.nanpercentile(comp_null, 97.5))
    out['n_low'] = int(np.sum(conc == 0.0))
    out['n_high'] = int(np.sum(conc == 1.0))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[r11: concentration-stratified + null spread] Int-A | zs_detrend | {NNULL} nulls x 2 schemes\n",
          flush=True)
    R = Parallel(n_jobs=18)(delayed(run_subject)(p) for p in subs)
    RES = {s: d for s, d in R if d}
    SID = sorted(RES)
    print(f"  n = {len(SID)} participants")

    # reproduction against r1 (real values and null means must be identical)
    r1 = json.load(open(os.path.join(OUT, 'r1_concentration.json')))['per_subject']
    worst = 0.0
    for s in SID:
        a = r1[str(s)]
        for m in ('pD_both', 'wc_raw', 'wc_comp'):
            for k_new, k_old in ((m, f'{m}|zs_detrend'), (f'NULLx|{m}', f'NULLx|{m}|zs_detrend'),
                                 (f'NULLw|{m}', f'NULLw|{m}|zs_detrend')):
                worst = max(worst, abs(RES[s][k_new] - a[k_old]))
    print(f"  [check] max |difference| from r1 over real values and null means: {worst:.2e}"
          f"  ({'IDENTICAL' if worst < 1e-12 else 'MISMATCH'})\n")

    gc = lambda k: np.array([RES[s].get(k, np.nan) for s in SID], float)
    rng = np.random.default_rng(11)
    summary = {}
    print(f"{'metric':14s}{'mean':>9s}{'NULLw':>9s}{'effect':>9s}{'95% CI (boot)':>20s}"
          f"{'p_w(t)':>9s}{'p_w(Wil)':>10s}{'n>0':>8s}")
    for m in ('wc_raw', 'wc_raw_low', 'wc_raw_high', 'wc_comp', 'wc_comp_low', 'wc_comp_high'):
        v, nw = gc(m), gc(f'NULLw|{m}')
        k = np.isfinite(v) & np.isfinite(nw)
        eff = v[k] - nw[k]
        boot = np.array([rng.choice(eff, len(eff)).mean() for _ in range(10000)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        pw = float(ttest_rel(v[k], nw[k]).pvalue)
        pwil = float(wilcoxon(eff).pvalue)
        summary[m] = dict(mean=float(v[k].mean()), nullw=float(nw[k].mean()), effect=float(eff.mean()),
                          ci95=[float(lo), float(hi)], p_w=pw, p_w_wilcoxon=pwil,
                          n=int(k.sum()), n_pos=int((v[k] > 0).sum()), n_above_null=int((eff > 0).sum()))
        print(f"{m:14s}{v[k].mean():>+9.4f}{nw[k].mean():>+9.4f}{eff.mean():>+9.4f}"
              f"   [{lo:+.4f}, {hi:+.4f}]{pw:>9.4f}{pwil:>10.4f}{int((v[k] > 0).sum()):>5d}/{int(k.sum())}")
    print()
    for base in ('wc_raw', 'wc_comp'):
        lo_v, hi_v = gc(f'{base}_low') - gc(f'NULLw|{base}_low'), gc(f'{base}_high') - gc(f'NULLw|{base}_high')
        k = np.isfinite(lo_v) & np.isfinite(hi_v)
        d = hi_v[k] - lo_v[k]
        p = float(ttest_rel(hi_v[k], lo_v[k]).pvalue)
        summary[f'{base}_high_minus_low'] = dict(diff=float(d.mean()), p_t=p, n=int(k.sum()))
        print(f"  {base}: high - low (null-corrected) = {d.mean():+.4f}, paired t p = {p:.3f}, n = {int(k.sum())}")
    nl, nh = gc('n_low'), gc('n_high')
    print(f"\n  trials per participant: low {int(np.median(nl))} (median), high {int(np.median(nh))} (median)")
    sd = gc('NULLx_sd|pD_both')
    print(f"  composite null SD per participant: median {np.median(sd):.4f}, range [{sd.min():.4f}, {sd.max():.4f}]")
    json.dump({'summary': summary, 'per_subject': {str(s): RES[s] for s in SID}, 'nnull': NNULL,
               'reproduction_max_abs_diff_vs_r1': worst},
              open(os.path.join(OUT, 'r11_conc_stratified.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r11_conc_stratified.json")


if __name__ == '__main__':
    main()
