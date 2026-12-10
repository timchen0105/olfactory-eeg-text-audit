"""
Camera-ready analysis K — can the rating prompt leak into the analysed window?
==========================================================================
Question: when do the odor offset, the rating interface and the earliest response occur
relative to EEG time zero, do they overlap the analysed window, and does performance hold after
excluding the rating prompt?

Int-A (Norden et al. 2026, PLOS Biology, Methods): sniff-triggered odor ON FOR 2 s; ratings are
collected "following each trial"; ITI >= 14 s. The raw BioSemi files carry only the odor/air
onset triggers (codes 1..64, ~20 s apart), so the prompt onset cannot be timed from the data.
We therefore restrict the features to windows that end while the odor is still being delivered
(0-2 s, 0-1.5 s, 0-1 s after onset), where no rating screen can be on, and rerun the exact
Table-2 estimator (+ concentration) from r1_concentration.py. The whole epoch (-1 .. +3.85 s)
is rerun as the reproduction check.
"""
import os, sys, glob, json, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR); sys.path.insert(0, OUT)
from scipy.stats import ttest_rel, wilcoxon
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp
from t7hj2_timefreq_features import load_tv, CODEMAP
import r1_concentration as R1

NNULL = int(os.environ.get('NNULL', '200'))
WINDOWS = {'whole (-1..3.85 s)': (-9, 99), 'post (0..3.85 s)': (0.0, 99),
           'odor on (0..2 s)': (0.0, 2.0), '0..1.5 s': (0.0, 1.5), '0..1 s': (0.0, 1.0)}
KEYS = ('raw', 'pD_both', 'pF_all')


def run_subject(p):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    ri, rp, idx = ti[:, 2].astype(float), ti[:, 3].astype(float), ti[:, 1].astype(float)
    code = ti[:, 0].astype(int)
    od = np.array([CODEMAP.get(int(c), -1) for c in code])
    out = {'_tspan': [float(tvec.min()), float(tvec.max())]}
    rng = np.random.default_rng(20261029 + sid)
    for wname, (t0, t1) in WINDOWS.items():
        ip = np.where((tvec >= t0) & (tvec < t1))[0]
        F = feats_bp([x[:, ip] for x in trials], fs)
        mag = F.mean(1)
        ok = (np.isfinite(ri) & np.isfinite(rp) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1))
        if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
            continue
        o = np.argsort(idx[ok])
        Fw, mw, y, aux, ix, ow, cw = F[ok][o], mag[ok][o], ri[ok][o], rp[ok][o], idx[ok][o], od[ok][o], code[ok][o]
        conc = np.array([1.0 if c in R1.HIGH else (np.nan if c == 64 else 0.0) for c in cw])
        real = R1.cell(Fw, mw, y, aux, ow, cw, conc, ix, True)
        nx = [R1.cell(Fw, mw, rng.permutation(y), aux, ow, cw, conc, ix, True) for _ in range(NNULL)]
        nw = [R1.cell(Fw, mw, R1.perm_within(y, cw, rng), aux, ow, cw, conc, ix, True) for _ in range(NNULL)]
        for k in KEYS:
            out[f'{wname}|{k}'] = real[k]
            out[f'{wname}|NULLx|{k}'] = float(np.nanmean([x[k] for x in nx if x]))
            out[f'{wname}|NULLw|{k}'] = float(np.nanmean([x[k] for x in nw if x]))
        out[f'{wname}|nsamp'] = int(len(ip))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[Rebuttal K: window restriction] Int-A | zs_detrend in-fold | {NNULL} nulls x 2 schemes\n", flush=True)
    R = Parallel(n_jobs=18)(delayed(run_subject)(p) for p in subs)
    RES = {s: d for s, d in R if d}; SID = sorted(RES)
    print(f"  n = {len(SID)} | epoch span in the release: {RES[SID[0]]['_tspan']}\n")
    gc = lambda k: np.array([RES[s].get(k, np.nan) for s in SID], float)
    print(f"{'window':22s}{'samples':>8s} | {'raw':>8s}{'p_x':>8s} | {'composite':>10s}{'p_x':>8s}{'p_w':>8s} | "
          f"{'comp+conc':>10s}{'p_w':>8s}{'Wil':>8s}{'n>0':>7s}")
    summary = {}
    for w in WINDOWS:
        row = {}
        for k in KEYS:
            v, nx, nw = gc(f'{w}|{k}'), gc(f'{w}|NULLx|{k}'), gc(f'{w}|NULLw|{k}')
            kk = np.isfinite(v) & np.isfinite(nx) & np.isfinite(nw)
            row[k] = dict(mean=float(v[kk].mean()), p_x=float(ttest_rel(v[kk], nx[kk]).pvalue),
                          p_w=float(ttest_rel(v[kk], nw[kk]).pvalue),
                          p_w_wilcoxon=float(wilcoxon(v[kk] - nw[kk]).pvalue), n_pos=int((v[kk] > 0).sum()),
                          n=int(kk.sum()))
        ns = int(np.median(gc(f'{w}|nsamp')))
        summary[w] = row
        print(f"{w:22s}{ns:>8d} | {row['raw']['mean']:>+8.4f}{row['raw']['p_x']:>8.4f} | "
              f"{row['pD_both']['mean']:>+10.4f}{row['pD_both']['p_x']:>8.4f}{row['pD_both']['p_w']:>8.4f} | "
              f"{row['pF_all']['mean']:>+10.4f}{row['pF_all']['p_w']:>8.4f}{row['pF_all']['p_w_wilcoxon']:>8.4f}"
              f"{row['pF_all']['n_pos']:>4d}/{row['pF_all']['n']}")
    json.dump(dict(summary=summary, nnull=NNULL, per_subject={str(s): RES[s] for s in SID}),
              open(os.path.join(OUT, 'r6_window.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r6_window.json   [check] whole row must equal Table 2: raw +0.0786, composite +0.0644")


if __name__ == '__main__':
    main()
