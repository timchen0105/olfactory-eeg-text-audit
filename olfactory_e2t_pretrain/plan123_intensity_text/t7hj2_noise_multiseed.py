"""
Is the "none of the 64 ablated cells is significant" verdict stable across RNG seeds?
====================================================================================
`t7hj2_noise_input_control.py` runs the Jo et al. input-ablation test once, with the per-subject
RNG seeded `np.random.default_rng(8080 + sid)`. An audit reported that 8080 is the single most
favourable of ten bases tried -- the only one under which no ablated cell reaches p<.05. The paper
currently prints that verdict, so it has to be checked.

TWO THINGS ARE TESTED HERE, because the audit implicates both.

1. SEED STABILITY. Rerun the whole battery under NSEED different bases and count, per seed, how
   many of the 64 ablated cells (4 ablation types x 4 read-outs x 4 regimes) reach p<.05.

2. THE ESTIMATOR ITSELF. The original averages the 20 repeat PREDICTIONS and then scores the
   averaged vector once:
       store[kind][ro].append(np.mean(acc[ro], axis=0))     # then one spearmanr
   With a rank-based score that averaging does not estimate the mean of the per-repeat
   correlations -- it scores a single smoothed vector whose rank profile is arbitrary. The
   defensible estimator computes rho PER REPEAT and averages the rhos. Both are computed here
   from the same fitted models, so the comparison is exact rather than argued.

Read: if PER-REP is stable across seeds while AVG-PRED is not, the paper should report PER-REP and
say so; the estimator lesson then belongs in the protocol. If BOTH flip across seeds, the
64-cell claim must be withdrawn.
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
from scipy.stats import spearmanr, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed
from t7hj2_noise_input_control import (ALPHA, NREP, REGIMES, INPUTS, READOUTS,
                                       substitute, D, LADDER)
from t7hj2_intensity_text import load, feats_bp, quantize, retrieve_levels, _resid
from t7hj2_timefreq_features import CODEMAP
from t7hj2_hubness_and_contrastive import retrieve

SEEDS = [8080, 11, 202, 3033, 4104, 5205, 6306, 7407, 9509, 12610]
ABLATED = [k for k in INPUTS if k != 'real']


def one_regime(F, r, od, E, axis, regime, rng):
    """Return BOTH estimators: {kind: {readout: (rho_avgpred, rho_perrep)}}."""
    splits = ([(np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3), od == H)
               for H in (0, 1, 2)] if regime.startswith('zs')
              else [(np.isin(np.arange(len(r)), tr), np.isin(np.arange(len(r)), te))
                    for tr, te in KFold(5, shuffle=True, random_state=0).split(F)])
    avg = {k: {ro: [] for ro in READOUTS} for k in INPUTS}      # per block, avg-pred score
    per = {k: {ro: [] for ro in READOUTS} for k in INPUTS}      # per block, mean of per-rep scores
    for trn, te in splits:
        if te.sum() < 5 or trn.sum() < 20:
            continue
        b = quantize(r[trn])
        sc = StandardScaler().fit(F[trn])
        Xtr, Xte = sc.transform(F[trn]), sc.transform(F[te])
        mt = Ridge(alpha=ALPHA).fit(Xtr, E[b])
        mn = Ridge(alpha=ALPHA).fit(Xtr, r[trn].astype(float))
        Xtr_s = Xtr[rng.permutation(len(Xtr))]
        mt_s = Ridge(alpha=ALPHA).fit(Xtr_s, E[b])
        mn_s = Ridge(alpha=ALPHA).fit(Xtr_s, r[trn].astype(float))
        tv = r[te]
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
        Fx, rx = F, r
        if regime.endswith('detrend'):
            Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
            rx = _resid(r, idx)
        got = one_regime(Fx, rx, od, E, axis, regime, rng)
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

    print(f"[noise-input control: SEED STABILITY] {len(SEEDS)} seed bases x {len(subs)} subjects")
    print(f"  64 ablated cells = {len(ABLATED)} ablations x {len(READOUTS)} readouts x {len(REGIMES)} regimes")
    print(f"  two estimators: AVG-PRED (what the paper ran) and PER-REP (score each repeat, then average)\n",
          flush=True)

    summary = {}
    for base in SEEDS:
        R = Parallel(n_jobs=16)(delayed(run_subject)(p, E, axis, base) for p in subs)
        res = {sid: o for sid, o in R if o}
        cells = sorted({k for o in res.values() for k in o})
        rows = []
        for c in cells:
            kind = c.split('|')[0]
            if kind not in ABLATED:
                continue
            va = np.array([o[c][0] for o in res.values() if c in o], float)
            vp = np.array([o[c][1] for o in res.values() if c in o], float)
            va, vp = va[np.isfinite(va)], vp[np.isfinite(vp)]
            if len(va) < 5 or len(vp) < 5:
                continue
            rows.append((c, np.mean(va), ttest_1samp(va, 0).pvalue,
                         np.mean(vp), ttest_1samp(vp, 0).pvalue))
        sa = sum(1 for _, _, pa, _, _ in rows if pa < .05)
        sp = sum(1 for _, _, _, _, pp in rows if pp < .05)
        mx_a = max((abs(m) for _, m, _, _, _ in rows), default=np.nan)
        mx_p = max((abs(m) for _, _, _, m, _ in rows), default=np.nan)
        summary[base] = dict(n_cells=len(rows), sig_avgpred=sa, sig_perrep=sp,
                             maxabs_avgpred=float(mx_a), maxabs_perrep=float(mx_p))
        print(f"  seed {base:>6d} | cells {len(rows):>2d} | AVG-PRED sig {sa:>2d}, max|rho| {mx_a:.3f}"
              f"   | PER-REP sig {sp:>2d}, max|rho| {mx_p:.3f}", flush=True)

    print("\n================ VERDICT ================")
    a = [v['sig_avgpred'] for v in summary.values()]
    p = [v['sig_perrep'] for v in summary.values()]
    print(f"  AVG-PRED (as published): seeds with ZERO significant cells = {sum(1 for x in a if x == 0)}/{len(a)}"
          f"   range {min(a)}-{max(a)}")
    print(f"  PER-REP  (defensible)  : seeds with ZERO significant cells = {sum(1 for x in p if x == 0)}/{len(p)}"
          f"   range {min(p)}-{max(p)}")
    json.dump(summary, open(os.path.join(SCR, 't7hj2_noise_multiseed.json'), 'w'), indent=1)
    print("\n[read] If PER-REP is 10/10 at zero while AVG-PRED is not, report PER-REP and add the")
    print("       estimator caveat to the protocol. If both vary, withdraw the 64-cell sentence.")


if __name__ == '__main__':
    main()
