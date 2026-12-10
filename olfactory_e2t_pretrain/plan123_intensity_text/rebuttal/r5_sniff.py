"""
Camera-ready analysis B — does the Int-A intensity effect survive SNIFF covariates (and concentration)?
=================================================================================================
The Int-A release ships
`respiration_data.mat` with the two covariates the source study entered into its mixed models
(`fitlme(... ~ intensity + valence + inh + auc + (1|subjects))`, cluster_and_linear_model.m):
  all_trials.sniffinhmag  -- inhalation magnitude of the sniff,    4855 values
  all_trials.sniffAUCinh  -- area under the inhalation curve,      4855 values
plus all_trials.sniffexhmag (exhalation magnitude), 46 subjects x 140 presented trials.

ALIGNMENT. 4855 = the retained ODOR trials (air excluded) of subjects 1..46 concatenated in
subject order; our release has 45 subjects (id 8 absent, its 108 odor trials skipped). Within a
subject the 4855-vector follows PRESENTATION order (trialinfo column 2 = presentation index
1..140), not file order. Gate: inhale vs exhale magnitude of the same sniff, where exhale is read
exactly by presentation index from the 46x140 matrix, must correlate under the chosen mapping and
not under mis-mappings (file order; circular shift within subject).

ESTIMATOR = r1_concentration.py (exact Table-2 pipeline) with sniff covariates, detrended in-fold
like the other covariates (trend fitted on training odor trials, since air trials have no sniff
values), added to the test-side partials.
"""
import os, sys, glob, json, re, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
import scipy.io as sio
from scipy.stats import spearmanr, rankdata, ttest_rel, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp, ALPHA
from t7hj2_timefreq_features import load_tv, CODEMAP

NNULL = int(os.environ.get('NNULL', '200'))
HIGH = {8, 16, 32}
METRICS = ('raw', 'pD_both', 'pS_sniff', 'pG_comp_sniff', 'pH_all',
           'sniff_inh_rating', 'sniff_auc_rating', 'pred_inh', 'pred_auc')


def build_sniff_map():
    R = sio.loadmat(os.path.join(D, 'respiration_data.mat'), squeeze_me=True,
                    struct_as_record=False)['all_trials']
    inh = np.asarray(R.sniffinhmag, float); auc = np.asarray(R.sniffAUCinh, float)
    exh = np.asarray(R.sniffexhmag, float)
    TI = {}
    for p in glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')):
        s = int(re.findall(r'/data/(\d+)/', p)[0])
        TI[s] = np.asarray(sio.loadmat(p, squeeze_me=True, struct_as_record=False,
                                       variable_names=['source_data_ROI'])['source_data_ROI'].trialinfo, float)
    present = sorted(TI)
    missing = [s for s in range(1, 47) if s not in TI]
    assert missing == [8], missing
    n_known = sum(int((TI[s][:, 0] != 64).sum()) for s in present)
    gap = len(inh) - n_known                          # odor trials of the absent subject
    pos, MAP = 0, {}
    for s in range(1, 47):
        if s not in TI:
            pos += gap; continue
        ti = TI[s]; rows = np.where(ti[:, 0] != 64)[0]
        rows = rows[np.argsort(ti[rows, 1])]          # presentation order
        MAP[s] = {int(ti[r, 1]): (inh[pos + k], auc[pos + k]) for k, r in enumerate(rows)}
        pos += len(rows)
    assert pos == len(inh)
    # ---- gate ----
    rng = np.random.default_rng(0)
    def gate(order):
        out = []
        p2 = 0
        for s in range(1, 47):
            if s not in TI:
                p2 += gap; continue
            ti = TI[s]; rows = np.where(ti[:, 0] != 64)[0]
            if order == 'presentation':
                rows = rows[np.argsort(ti[rows, 1])]
            n = len(rows); seg = inh[p2:p2 + n]; p2 += n
            e = exh[s - 1, ti[rows, 1].astype(int) - 1]
            if order == 'shift':
                rows2 = rows[np.argsort(ti[rows, 1])]
                e = exh[s - 1, ti[rows2, 1].astype(int) - 1]; seg = np.roll(seg, n // 2)
            out.append(spearmanr(seg, e).correlation)
        return np.array(out)
    g = {k: gate(k) for k in ('presentation', 'file', 'shift')}
    null = []
    for _ in range(1000):
        p3, vals = 0, []
        for s in range(1, 47):
            if s not in TI:
                p3 += gap; continue
            ti = TI[s]; rows = np.where(ti[:, 0] != 64)[0]; rows = rows[np.argsort(ti[rows, 1])]
            n = len(rows); seg = inh[p3:p3 + n]; p3 += n
            vals.append(spearmanr(rng.permutation(seg), exh[s - 1, ti[rows, 1].astype(int) - 1]).correlation)
        null.append(np.nanmedian(vals))
    p_gate = (1 + np.sum(np.array(null) >= np.nanmedian(g['presentation']))) / (1 + len(null))
    return MAP, g, p_gate, gap


def partial(a, b, ctrl):
    ra, rb = rankdata(a), rankdata(b)
    Z = np.column_stack([np.ones_like(ra)] + [rankdata(c) for c in ctrl])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return spearmanr(res(ra), res(rb)).correlation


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
        fo = trn & np.isfinite(sinh)                  # sniff exists on odor trials only
        si = np.where(np.isfinite(sinh), rin(np.nan_to_num(sinh), fo), np.nan)
        sa = np.where(np.isfinite(sauc), rin(np.nan_to_num(sauc), fo), np.nan)
        sc = StandardScaler().fit(Fx[trn])
        Ztr, Zte = sc.transform(Fx[trn]), sc.transform(Fx[te])
        p_y = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, yy[trn]).predict(Zte)).ravel()
        p_o = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, ax[trn]).predict(Zte)).ravel()
        yte, mte, cte, ite, ate = yy[te], mg[te], conc[te], si[te], sa[te]
        acc['raw'].append(spearmanr(p_y, yte).correlation)
        acc['pD_both'].append(partial(p_y, yte, [mte, p_o]))
        acc['pS_sniff'].append(partial(p_y, yte, [ite, ate]))
        acc['pG_comp_sniff'].append(partial(p_y, yte, [mte, p_o, ite, ate]))
        acc['pH_all'].append(partial(p_y, yte, [mte, p_o, ite, ate, cte]))
        acc['sniff_inh_rating'].append(spearmanr(ite, yte).correlation)
        acc['sniff_auc_rating'].append(spearmanr(ate, yte).correlation)
        acc['pred_inh'].append(spearmanr(p_y, ite).correlation)
        acc['pred_auc'].append(spearmanr(p_y, ate).correlation)
    if not acc['raw']:
        return None
    return {m: float(np.nanmean(v)) for m, v in acc.items()}


def perm_within(y, code, rng):
    yp = y.copy()
    for c in np.unique(code):
        k = np.where(code == c)[0]; yp[k] = y[rng.permutation(k)]
    return yp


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
    out = {f'{k}': v for k, v in real.items()}
    nx = [cell(F, mag, rng.permutation(ri), rp, od, conc, sinh, sauc, idx) for _ in range(NNULL)]
    nw = [cell(F, mag, perm_within(ri, code, rng), rp, od, conc, sinh, sauc, idx) for _ in range(NNULL)]
    for k in real:
        out[f'NULLx|{k}'] = float(np.nanmean([x[k] for x in nx if x]))
        out[f'NULLw|{k}'] = float(np.nanmean([x[k] for x in nw if x]))
    out['_n_sniff_odor'] = int(np.isfinite(sinh).sum())
    out['_auc_zero_frac'] = float(np.mean(sauc[np.isfinite(sauc)] == 0))
    return sid, out


def main():
    smap, g, p_gate, gap = build_sniff_map()
    print(f"[Rebuttal B: sniff] alignment gate: absent subject 8 skipped ({gap} odor trials)")
    for k, v in g.items():
        print(f"   inhale vs exhale magnitude, {k:12s} mapping: median rho {np.nanmedian(v):+.3f}, "
              f"positive {np.sum(v > 0)}/{len(v)}")
    print(f"   permutation p (presentation mapping vs 1000 within-subject shuffles) = {p_gate:.4f}\n",
          flush=True)
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    R = Parallel(n_jobs=18)(delayed(run_subject)(p, smap) for p in subs)
    RES = {s: d for s, d in R if d}; SID = sorted(RES)
    ns = np.array([RES[s]['_n_sniff_odor'] for s in SID]); az = np.array([RES[s]['_auc_zero_frac'] for s in SID])
    print(f"  n = {len(SID)} participants; odor trials with sniff values per participant: median {int(np.median(ns))}"
          f"; sniff AUC = 0 on {100*az.mean():.0f}% of odor trials (as released)\n")
    gc = lambda k: np.array([RES[s].get(k, np.nan) for s in SID], float)
    print(f"  zs_detrend (in-fold), NNULL={NNULL}")
    print(f"{'metric':18s}{'mean':>9s}{'NULLx':>9s}{'p_x':>8s}{'NULLw':>9s}{'p_w':>8s}{'p_w(Wil)':>10s}{'n>0':>8s}")
    summary = {}
    for k in METRICS:
        v, nx, nw = gc(k), gc(f'NULLx|{k}'), gc(f'NULLw|{k}')
        kk = np.isfinite(v) & np.isfinite(nx) & np.isfinite(nw)
        px = float(ttest_rel(v[kk], nx[kk]).pvalue); pw = float(ttest_rel(v[kk], nw[kk]).pvalue)
        try:
            pwil = float(wilcoxon(v[kk] - nw[kk]).pvalue)
        except ValueError:
            pwil = float('nan')
        summary[k] = dict(mean=float(v[kk].mean()), nullx=float(nx[kk].mean()), p_x=px,
                          nullw=float(nw[kk].mean()), p_w=pw, p_w_wilcoxon=pwil, n_pos=int((v[kk] > 0).sum()),
                          n=int(kk.sum()))
        print(f"{k:18s}{v[kk].mean():>+9.4f}{nx[kk].mean():>+9.4f}{px:>8.4f}{nw[kk].mean():>+9.4f}{pw:>8.4f}"
              f"{pwil:>10.4f}{int((v[kk] > 0).sum()):>5d}/{int(kk.sum())}")
    json.dump(dict(summary=summary, gate={k: [float(x) for x in v] for k, v in g.items()}, p_gate=p_gate,
                   per_subject={str(s): RES[s] for s in SID}, nnull=NNULL),
              open(os.path.join(OUT, 'r5_sniff.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r5_sniff.json   [check] raw/pD_both must equal Table 2: +0.0786 / +0.0644")


if __name__ == '__main__':
    main()
