"""
Camera-ready analysis B2 — the source study's own covariate set: sniff amplitude, sniff AUC AND valence.
====================================================================================================
The source study included sniff amplitude, sniff AUC and valence as covariates (its mixed
model: fitlme(... ~ intensity + valence + inh + auc + (1|subjects)), cluster_and_linear_model.m).
Our composite partials the EEG's cross-trained PREDICTION of valence, not the valence RATING itself.
This adds the rating (in-fold detrended like every covariate) to the test-side partials of r5_sniff.py.
Everything else is r5 unchanged: exact Table-2 estimator, NNULL across-trial (x) and
within-odorant x concentration (w) permutations.
"""
import os, sys, glob, json, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR); sys.path.insert(0, OUT)
from scipy.stats import spearmanr, ttest_rel, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp, ALPHA
from t7hj2_timefreq_features import load_tv, CODEMAP
from r5_sniff import build_sniff_map, partial, perm_within, HIGH

NNULL = int(os.environ.get('NNULL', '200'))
METRICS = ('raw', 'pD_both', 'pH_all', 'pV_val', 'pSV_source', 'pSVC_source_conc', 'pAll_val', 'val_rating')


def cell(F, mag, y, aux, od, conc, sinh, sauc, idx):
    acc = {m: [] for m in METRICS}
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    for H in (0, 1, 2):
        trn = np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3)
        te = od == H
        if trn.sum() < 20 or te.sum() < 8:
            continue
        rin = lambda v, m=trn: v - Z @ np.linalg.lstsq(Z[m], v[m], rcond=None)[0]
        Fx = np.column_stack([rin(F[:, j]) for j in range(F.shape[1])])
        mg, yy, ax = rin(mag), rin(y), rin(aux)
        fo = trn & np.isfinite(sinh)
        si = np.where(np.isfinite(sinh), rin(np.nan_to_num(sinh), fo), np.nan)
        sa = np.where(np.isfinite(sauc), rin(np.nan_to_num(sauc), fo), np.nan)
        sc = StandardScaler().fit(Fx[trn])
        Ztr, Zte = sc.transform(Fx[trn]), sc.transform(Fx[te])
        p_y = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, yy[trn]).predict(Zte)).ravel()
        p_o = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, ax[trn]).predict(Zte)).ravel()
        yte, mte, cte, ite, ate, vte = yy[te], mg[te], conc[te], si[te], sa[te], ax[te]
        acc['raw'].append(spearmanr(p_y, yte).correlation)
        acc['pD_both'].append(partial(p_y, yte, [mte, p_o]))
        acc['pH_all'].append(partial(p_y, yte, [mte, p_o, ite, ate, cte]))
        acc['pV_val'].append(partial(p_y, yte, [vte]))
        acc['pSV_source'].append(partial(p_y, yte, [ite, ate, vte]))
        acc['pSVC_source_conc'].append(partial(p_y, yte, [ite, ate, vte, cte]))
        acc['pAll_val'].append(partial(p_y, yte, [mte, p_o, ite, ate, cte, vte]))
        acc['val_rating'].append(spearmanr(vte, yte).correlation)
    if not acc['raw']:
        return None
    return {m: float(np.nanmean(v)) for m, v in acc.items()}


def run_subject(p, smap):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    F = feats_bp(trials, fs); mag = F.mean(1)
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
    m = smap[sid]
    sinh = np.array([m[int(i)][0] if (c != 64 and int(i) in m) else np.nan for i, c in zip(idx, code)])
    sauc = np.array([m[int(i)][1] if (c != 64 and int(i) in m) else np.nan for i, c in zip(idx, code)])
    rng = np.random.default_rng(20261028 + sid)
    real = cell(F, mag, ri, rp, od, conc, sinh, sauc, idx)
    out = dict(real)
    nx = [cell(F, mag, rng.permutation(ri), rp, od, conc, sinh, sauc, idx) for _ in range(NNULL)]
    nw = [cell(F, mag, perm_within(ri, code, rng), rp, od, conc, sinh, sauc, idx) for _ in range(NNULL)]
    for k in real:
        out[f'NULLx|{k}'] = float(np.nanmean([x[k] for x in nx if x]))
        out[f'NULLw|{k}'] = float(np.nanmean([x[k] for x in nw if x]))
    return sid, out


def main():
    smap, g, p_gate, gap = build_sniff_map()
    print(f"[Rebuttal B2: source covariates incl. valence] sniff alignment gate p = {p_gate:.4f}\n", flush=True)
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    R = Parallel(n_jobs=18)(delayed(run_subject)(p, smap) for p in subs)
    RES = {s: d for s, d in R if d}; SID = sorted(RES)
    gc = lambda k: np.array([RES[s].get(k, np.nan) for s in SID], float)
    print(f"  n = {len(SID)} | zs_detrend in-fold | NNULL = {NNULL}")
    print(f"{'metric':20s}{'mean':>9s}{'NULLx':>9s}{'p_x':>8s}{'NULLw':>9s}{'p_w':>8s}{'p_w(Wil)':>10s}{'n>0':>8s}")
    summary = {}
    for k in METRICS:
        v, nx, nw = gc(k), gc(f'NULLx|{k}'), gc(f'NULLw|{k}')
        kk = np.isfinite(v) & np.isfinite(nx) & np.isfinite(nw)
        px = float(ttest_rel(v[kk], nx[kk]).pvalue); pw = float(ttest_rel(v[kk], nw[kk]).pvalue)
        pwil = float(wilcoxon(v[kk], nw[kk]).pvalue)
        npos = int(np.sum(v[kk] > nw[kk]))
        summary[k] = dict(mean=float(np.nanmean(v)), nullx=float(np.nanmean(nx)), p_x=px,
                          nullw=float(np.nanmean(nw)), p_w=pw, p_w_wilcoxon=pwil, n_above_nullw=npos, n=int(kk.sum()))
        print(f"{k:20s}{np.nanmean(v):>+9.4f}{np.nanmean(nx):>+9.4f}{px:>8.4f}{np.nanmean(nw):>+9.4f}{pw:>8.4f}"
              f"{pwil:>10.4f}{npos:>5d}/{kk.sum()}")
    json.dump(dict(summary=summary, nnull=NNULL, per_subject={str(s): RES[s] for s in SID}),
              open(os.path.join(OUT, 'r5b_valence.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r5b_valence.json")
    print("  pV_val = intensity pred vs rating | valence rating; pSV_source = | sniff inh + AUC + valence (source "
          "study's set); pSVC = + concentration; pAll_val = composite + sniff + concentration + valence")


if __name__ == '__main__':
    main()
