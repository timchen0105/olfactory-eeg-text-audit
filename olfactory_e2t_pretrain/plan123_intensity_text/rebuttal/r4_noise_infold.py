"""
Camera-ready analysis C3 — the noise-input battery (Jo et al.-style input ablation) rerun with
in-fold detrending.
=========================================================================================
The submitted noise battery predates the
in-fold correction. `t7hj2_noise_multiseed.py` residualises features and ratings on the
acquisition trend over all trials before splitting (detrend regimes).

Identical to t7hj2_noise_multiseed.one_regime except that, in the detrend regimes, the trend is
fitted on the TRAINING split of each fold / held-out-odorant split and applied to both sides.
Same 10 seed bases, same 4 ablations (shuffled rows, Gaussian, column-shuffled, shuffled train
and test), same 4 read-outs, NREP = 20 repeats, both estimators (AVG-PRED and PER-REP).
"""
import os, sys, glob, json, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from scipy.stats import spearmanr, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed
from t7hj2_noise_input_control import ALPHA, NREP, REGIMES, INPUTS, READOUTS, substitute, D, LADDER
from t7hj2_intensity_text import load, feats_bp, quantize, retrieve_levels
from t7hj2_timefreq_features import CODEMAP
from t7hj2_hubness_and_contrastive import retrieve

SEEDS = [8080, 11, 202, 3033, 4104, 5205, 6306, 7407, 9509, 12610]
ABLATED = [k for k in INPUTS if k != 'real']


def one_regime(F, r, idx, od, E, axis, regime, rng):
    splits = ([(np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3), od == H)
               for H in (0, 1, 2)] if regime.startswith('zs')
              else [(np.isin(np.arange(len(r)), tr), np.isin(np.arange(len(r)), te))
                    for tr, te in KFold(5, shuffle=True, random_state=0).split(F)])
    Zt = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    avg = {k: {ro: [] for ro in READOUTS} for k in INPUTS}
    per = {k: {ro: [] for ro in READOUTS} for k in INPUTS}
    for trn, te in splits:
        if te.sum() < 5 or trn.sum() < 20:
            continue
        if regime.endswith('detrend'):                        # in-fold: trend from training rows only
            M = np.column_stack([F, r])
            M = M - Zt @ np.linalg.lstsq(Zt[trn], M[trn], rcond=None)[0]
            Fx, rx = M[:, :-1], M[:, -1]
        else:
            Fx, rx = F, r
        b = quantize(rx[trn])
        sc = StandardScaler().fit(Fx[trn])
        Xtr, Xte = sc.transform(Fx[trn]), sc.transform(Fx[te])
        mt = Ridge(alpha=ALPHA).fit(Xtr, E[b])
        mn = Ridge(alpha=ALPHA).fit(Xtr, rx[trn].astype(float))
        Xtr_s = Xtr[rng.permutation(len(Xtr))]
        mt_s = Ridge(alpha=ALPHA).fit(Xtr_s, E[b])
        mn_s = Ridge(alpha=ALPHA).fit(Xtr_s, rx[trn].astype(float))
        tv = rx[te]
        for kind in INPUTS:
            reps = 1 if kind == 'real' else NREP
            acc = {ro: [] for ro in READOUTS}
            for _ in range(reps):
                if kind == 'shuffled_both':
                    Z = substitute(Xte, 'shuffled_rows', rng); M_t, M_n = mt_s, mn_s
                else:
                    Z = substitute(Xte, kind, rng); M_t, M_n = mt, mn
                P = M_t.predict(Z)
                acc['numeric'].append(np.asarray(M_n.predict(Z)).ravel())
                acc['text_axis'].append(P @ axis)
                acc['text_argmax'].append(retrieve_levels(P, E).astype(float))
                acc['text_sinkhorn'].append(retrieve(P, E, 'sinkhorn').astype(float))
            for ro in READOUTS:
                if len(tv) < 5:
                    continue
                stack = acc[ro]
                m = np.mean(stack, axis=0) if reps > 1 else stack[0]
                if np.std(m) > 0:
                    avg[kind][ro].append(spearmanr(m, tv).correlation)
                rr = [spearmanr(v, tv).correlation for v in stack if np.std(v) > 0]
                if rr:
                    per[kind][ro].append(float(np.nanmean(rr)))
    out = {}
    for kind in INPUTS:
        out[kind] = {}
        for ro in READOUTS:
            a, p = avg[kind][ro], per[kind][ro]
            out[kind][ro] = (float(np.nanmean(a)) if len(a) >= 2 else np.nan,
                             float(np.nanmean(p)) if len(p) >= 2 else np.nan)
    return out


def run_subject(p, E, axis, base):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs = load(p)
    F = feats_bp(trials, fs)
    r, idx = ti[:, 2].astype(float), ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1)
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    o = np.argsort(idx[ok])
    F, r, idx, od = F[ok][o], r[ok][o], idx[ok][o], od[ok][o]
    rng = np.random.default_rng(base + sid)
    out = {}
    for regime in REGIMES:
        got = one_regime(F, r, idx, od, E, axis, regime, rng)
        for kind in got:
            for ro in got[kind]:
                out[f'{kind}|{ro}|{regime}'] = got[kind][ro]
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    E = SentenceTransformer('all-MiniLM-L6-v2', device='cpu').encode(
        LADDER, normalize_embeddings=True).astype(np.float64)
    axis = E[-1] - E[0]; axis /= np.linalg.norm(axis)
    print(f"[Rebuttal C3: noise battery in-fold] {len(SEEDS)} seed bases x {len(subs)} subjects | "
          f"{len(ABLATED)} ablations x {len(READOUTS)} read-outs x {len(REGIMES)} regimes\n", flush=True)
    summary, real_cells, all_abl = {}, {}, []
    for base in SEEDS:
        R = Parallel(n_jobs=18)(delayed(run_subject)(p, E, axis, base) for p in subs)
        res = {sid: o for sid, o in R if o}
        cells = sorted({k for o in res.values() for k in o})
        rows = []
        for c in cells:
            kind, ro, reg = c.split('|')
            vp = np.array([o[c][1] for o in res.values() if c in o], float); vp = vp[np.isfinite(vp)]
            va = np.array([o[c][0] for o in res.values() if c in o], float); va = va[np.isfinite(va)]
            if kind == 'real':
                real_cells.setdefault(c, []).append(float(vp.mean()))
                continue
            if len(vp) < 5:
                continue
            rows.append((c, vp.mean(), ttest_1samp(vp, 0).pvalue, va.mean(), ttest_1samp(va, 0).pvalue))
            all_abl.append(dict(seed=base, cell=c, perrep=float(vp.mean()), p_perrep=float(rows[-1][2]),
                                avgpred=float(va.mean()), p_avgpred=float(rows[-1][4])))
        sp = sum(1 for r_ in rows if r_[2] < .05); sa = sum(1 for r_ in rows if r_[4] < .05)
        mp = max(abs(r_[1]) for r_ in rows); ma = max(abs(r_[3]) for r_ in rows)
        summary[base] = dict(n_cells=len(rows), sig_perrep=sp, maxabs_perrep=float(mp),
                             sig_avgpred=sa, maxabs_avgpred=float(ma))
        print(f"  seed {base:>6d} | cells {len(rows)} | PER-REP sig {sp:>2d}, max|rho| {mp:.4f} | "
              f"AVG-PRED sig {sa:>2d}, max|rho| {ma:.4f}", flush=True)
    vals = np.array([a['perrep'] for a in all_abl])
    print(f"\n  ablated seed x cell values (PER-REP): n = {len(vals)}, max |rho| = {np.abs(vals).max():.4f}, "
          f"mean = {vals.mean():+.4f}")
    print("  real input, PER-REP (identical across seeds except the shuffled-train draw):")
    for reg in REGIMES:
        print(f"    {reg:11s}" + "  ".join(f"{ro}={np.mean(real_cells.get(f'real|{ro}|{reg}', [np.nan])):+.4f}"
                                          for ro in READOUTS))
    json.dump(dict(summary={str(k): v for k, v in summary.items()}, ablated=all_abl,
                   real={k: float(np.mean(v)) for k, v in real_cells.items()}),
              open(os.path.join(OUT, 'r4_noise_infold.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r4_noise_infold.json")


if __name__ == '__main__':
    main()
