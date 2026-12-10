"""
t7hj2 TIME-FREQUENCY intermediate features: does keeping COARSE TEMPORAL resolution help?
=========================================================================================
The audited winner is whole-trial log band-power (6 bands x 4 OB/PC ROI = 24d) with time collapsed.
Reviewer question: "why average the whole segment -- shouldn't you keep the time course?"
This runs the intermediate ground between 'time fully collapsed' (band-power) and 'full sequence'
(LSTM/attention, infeasible at ~120 trials/subject).

DATA FACT (probed): fs=512Hz, epoch -1.000..+3.850 s (2484 samples), 4 ROI channels.
  => the current 'whole' feature INCLUDES 1 s of PRE-stimulus baseline (20% of the epoch).

FEATURE VARIANTS (all 4 ROI channels, identical nperseg=256 so frequency resolution is matched):
  whole      : welch over the full -1..3.85 s epoch (CURRENT AUDITED BASELINE)          24d
  post       : welch over 0..3.85 s only (drop pre-stimulus)                            24d
  pre        : welch over -1..0 s only  <-- RED-FLAG CONTROL. The stimulus has not
               happened yet, so this MUST be at/near null. If 'pre' predicts the rating
               as well as 'post', the whole result is drift/arousal state, not odor response. 24d
  post_T{k}  : post-stimulus split into k equal segments, band-power per segment
               <-- THE TIME-FREQUENCY INTERMEDIATE (k=2,3,4,6)                      48/72/96/144d
  dB         : log-power(post) - log-power(pre) = baseline-normalised (ERSP-style)       24d
  dB_T{k}    : per-segment baseline-normalised power (k=2,3)                          48/72d
  erp{k}     : TIME-DOMAIN ERP amplitude, baseline-corrected, k bins over post
               <-- tests the 'ERP contributes 0' claim (erp6 is DIMENSION-MATCHED to whole) 24/48d

EVALUATED under all four regimes used elsewhere in this project, on ONE common subject set so
every comparison is paired:
  cv         : within-subject shuffled 5-fold                       (Plan 3)
  detrend    : acquisition-index linear+quadratic detrend of BOTH features and ratings, then 5-fold
  zs         : leave-one-ODORANT-out, zero-shot to an unseen odorant (Plan 2), air in train
  zs_detrend : same, detrended
Metrics: numeric ridge Spearman (the audited PRIMARY) and 7-rung text-ladder retrieval Spearman.
For zs both POOLED and WITHIN-held-odorant (Simpson-proof) are reported.
Null: NNULL shuffles of the ratings per subject per cell, averaged -> paired t-test vs real.

*** MULTIPLE-COMPARISON HONESTY ***
This is a FEATURE SWEEP over 11 variants. That is exactly the researcher-degree-of-freedom that
sank the Kato window scan. Therefore: 'whole' is the PRE-REGISTERED baseline, and a TF variant only
counts as an improvement if it (a) beats 'whole' in a PAIRED across-subject test, (b) survives
Bonferroni over the number of variants, and (c) replicates in the zero-shot (zs) regime, not just cv.
Everything is printed -- no variant is hidden.

CPU-parallel over subjects; OMP_NUM_THREADS=1.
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
from t7hj2_intensity_text import BANDS, LADDER, NRUNG, quantize, retrieve_levels, _resid
from scipy.io import loadmat
from scipy.signal import welch
from scipy.stats import spearmanr, ttest_rel, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

D = os.path.join(PROJECT_ROOT, 'raw_data/external_olfactory/lundstrom_t7hj2')
ALPHA = 100.0
NPERSEG = 256                       # matched frequency resolution (2 Hz) for every variant
NNULL = 10
CODEMAP = {1: 0, 8: 0, 2: 1, 16: 1, 4: 2, 32: 2, 64: 3}
MODES = ['whole', 'post', 'pre', 'post_T2', 'post_T3', 'post_T4', 'post_T6',
         'dB', 'dB_T2', 'dB_T3', 'erp6', 'erp12']
REGIMES = ['cv', 'detrend', 'zs', 'zs_detrend']


# ------------------------------------------------------------------ loading / features
def load_tv(p):
    m = loadmat(p, squeeze_me=True, struct_as_record=False)['source_data_ROI']
    ti = np.asarray(m.trialinfo, dtype=float)
    tr = [np.asarray(t, dtype=np.float64) for t in np.asarray(m.trial).ravel()]
    tr = [t if t.shape[0] <= 8 else t.T for t in tr]
    tvec = np.asarray(np.asarray(m.time).ravel()[0], dtype=float)
    fs = float(round(1.0 / np.median(np.diff(tvec))))
    return tr, ti, fs, tvec


def _bp(seg, fs):
    """(ch,time) -> (6*ch,) log band-power, band-major to match the audited feature order."""
    f, p = welch(seg, fs=fs, nperseg=min(NPERSEG, seg.shape[1]), axis=1)
    return np.log(np.concatenate([p[:, (f >= lo) & (f < hi)].mean(1) for lo, hi in BANDS]) + 1e-24)


def build(trials, fs, tvec, mode):
    ipre = np.where(tvec < 0)[0]
    ipost = np.where(tvec >= 0)[0]
    out = []
    for x in trials:
        if mode == 'whole':
            v = _bp(x, fs)
        elif mode == 'post':
            v = _bp(x[:, ipost], fs)
        elif mode == 'pre':
            v = _bp(x[:, ipre], fs)
        elif mode.startswith('post_T'):
            k = int(mode[6:])
            v = np.concatenate([_bp(x[:, s], fs) for s in np.array_split(ipost, k)])
        elif mode == 'dB':
            v = _bp(x[:, ipost], fs) - _bp(x[:, ipre], fs)
        elif mode.startswith('dB_T'):
            k = int(mode[4:]); b = _bp(x[:, ipre], fs)
            v = np.concatenate([_bp(x[:, s], fs) - b for s in np.array_split(ipost, k)])
        elif mode.startswith('erp'):
            k = int(mode[3:]); xx = x - x[:, ipre].mean(1, keepdims=True)
            v = np.concatenate([xx[:, s].mean(1) for s in np.array_split(ipost, k)])
        else:
            raise ValueError(mode)
        out.append(v)
    return np.stack(out)


# ------------------------------------------------------------------ evaluation
def _fitpred(Ftr, Ttr, Fte):
    sc = StandardScaler().fit(Ftr)
    m = Ridge(alpha=ALPHA).fit(sc.transform(Ftr), Ttr)
    return m.predict(sc.transform(Fte))


def cv_metrics(F, r, E_text, splits):
    n = len(r); b = quantize(r)
    predn = np.zeros(n); Pt = np.zeros((n, E_text.shape[1]))
    for tr, te in splits:
        predn[te] = _fitpred(F[tr], r[tr].astype(float), F[te])
        Pt[te] = _fitpred(F[tr], E_text[b[tr]], F[te])
    lvl = retrieve_levels(Pt, E_text)
    return (spearmanr(predn, r).correlation, spearmanr(lvl, r).correlation, np.nan, np.nan)


def zs_metrics(F, r, od, E_text):
    pn, pt, tru = [], [], []
    for H in (0, 1, 2):
        te = od == H
        tr = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)   # air in train
        if te.sum() < 8 or tr.sum() < 20:
            continue
        btr = quantize(r[tr])
        pn.append(_fitpred(F[tr], r[tr].astype(float), F[te]))
        pt.append(retrieve_levels(_fitpred(F[tr], E_text[btr], F[te]), E_text))
        tru.append(r[te])
    if len(tru) < 2:
        return (np.nan,) * 4
    npool = spearmanr(np.concatenate(pn), np.concatenate(tru)).correlation
    tpool = spearmanr(np.concatenate(pt), np.concatenate(tru)).correlation
    nw = np.nanmean([spearmanr(p, t).correlation for p, t in zip(pn, tru) if len(t) >= 5])
    tw = np.nanmean([spearmanr(p, t).correlation for p, t in zip(pt, tru) if len(t) >= 5])
    return (npool, tpool, float(nw), float(tw))


def eval_cell(F, r, od, idx, regime, E_text, seed):
    """-> dict(num, txt, num_w, txt_w, num_null, txt_null, num_w_null, txt_w_null)"""
    rng = np.random.default_rng(seed)
    Fx, rx = F, r
    if regime.endswith('detrend'):
        Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
        rx = _resid(r, idx)
    zs = regime.startswith('zs')
    splits = None if zs else list(KFold(5, shuffle=True, random_state=0).split(Fx))
    run = (lambda rr: zs_metrics(Fx, rr, od, E_text)) if zs else (lambda rr: cv_metrics(Fx, rr, E_text, splits))
    real = run(rx)
    nulls = np.array([run(rng.permutation(rx)) for _ in range(NNULL)], float)
    nm = np.nanmean(nulls, 0)
    k = ['num', 'txt', 'num_w', 'txt_w']
    return {**{k[i]: float(real[i]) for i in range(4)},
            **{k[i] + '_null': float(nm[i]) for i in range(4)}}


def run_subject(p, E_text, seed=0):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    r = ti[:, 2].astype(float); idx = ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    base_ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0)
    if base_ok.sum() < 40 or len(set(od[base_ok & (od < 3)])) < 3:
        return sid, None
    res = {}
    for mode in MODES:
        F = build(trials, fs, tvec, mode)
        ok = base_ok & np.isfinite(F).all(1)
        if ok.sum() < 40:
            continue
        o = np.argsort(idx[ok])                                    # chronological
        Fm, rm, idm, odm = F[ok][o], r[ok][o], idx[ok][o], od[ok][o]
        res[mode] = {reg: eval_cell(Fm, rm, odm, idm, reg, E_text, seed + 7 * sid)
                     for reg in REGIMES}
        res[mode]['dims'] = int(Fm.shape[1])
    return sid, res


# ------------------------------------------------------------------ main
def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_text = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    print(f"[t7hj2 time-frequency sweep] {len(subs)} subject files | {len(MODES)} feature variants "
          f"| {len(REGIMES)} regimes | {NNULL} rating-shuffles/cell", flush=True)
    print("  epoch -1.000..3.850 s @ 512 Hz, 4 OB/PC ROI channels; nperseg=256 (2 Hz) for every variant\n",
          flush=True)

    R = Parallel(n_jobs=min(16, len(subs)), verbose=5)(delayed(run_subject)(p, E_text) for p in subs)
    DATA = {sid: res for sid, res in R if res}
    common = sorted(set.intersection(*[set(v) for v in DATA.values()]))
    print(f"\n  usable subjects: {len(DATA)} | variants present in all: {len(common)}", flush=True)

    def col(mode, reg, key):
        return np.array([DATA[s][mode][reg][key] for s in sorted(DATA)
                         if mode in DATA[s] and np.isfinite(DATA[s][mode][reg][key])], float)

    summary = {}
    for reg in REGIMES:
        wk = 'num_w' if reg.startswith('zs') else 'num'
        print(f"\n{'='*104}\n  REGIME = {reg}"
              f"{'   (within-held-odorant, Simpson-proof)' if reg.startswith('zs') else ''}\n{'='*104}")
        print(f"{'variant':10s}{'dims':>6s}{'numRho':>9s}{'n>0':>6s}{'null':>8s}{'p vs null':>11s}"
              f"{'p vs 0':>9s}{'p vs whole':>12s}{'txtRho':>9s}{'p vs null':>11s}")
        base = col('whole', reg, wk)
        for mode in MODES:
            if mode not in common:
                continue
            v = col(mode, reg, wk); nl = col(mode, reg, wk + '_null')
            t = col(mode, reg, 'txt_w' if reg.startswith('zs') else 'txt')
            tn = col(mode, reg, ('txt_w' if reg.startswith('zs') else 'txt') + '_null')
            dims = DATA[sorted(DATA)[0]][mode]['dims']
            pn = ttest_rel(v, nl).pvalue if len(v) == len(nl) else np.nan
            p0 = ttest_1samp(v, 0).pvalue
            pw = ttest_rel(v, base).pvalue if (mode != 'whole' and len(v) == len(base)) else np.nan
            ptn = ttest_rel(t, tn).pvalue if len(t) == len(tn) else np.nan
            flag = ''
            if mode == 'whole': flag = '  <- baseline'
            if mode == 'pre':   flag = '  <- RED-FLAG control'
            print(f"{mode:10s}{dims:>6d}{v.mean():>+9.3f}{int((v > 0).sum()):>4d}/{len(v):<2d}"
                  f"{nl.mean():>+8.3f}{pn:>11.4f}{p0:>9.4f}"
                  f"{(f'{pw:.4f}' if np.isfinite(pw) else '-'):>12s}{t.mean():>+9.3f}{ptn:>11.4f}{flag}")
            summary.setdefault(reg, {})[mode] = dict(dims=dims, num=float(v.mean()), num_null=float(nl.mean()),
                                                     p_null=float(pn), p_zero=float(p0),
                                                     p_vs_whole=float(pw) if np.isfinite(pw) else None,
                                                     txt=float(t.mean()), txt_p_null=float(ptn), n=int(len(v)))
    nvar = len([m for m in MODES if m in common])
    json.dump(dict(n_subjects=len(DATA), n_variants=nvar, nnull=NNULL, alpha=ALPHA,
                   bonferroni_threshold=0.05 / nvar, summary=summary),
              open(os.path.join(SCR, 't7hj2_timefreq_features.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_timefreq_features.json")
    print(f"[Bonferroni] {nvar} variants -> a variant beating 'whole' needs p < {0.05/nvar:.4f}, "
          f"AND must replicate in zs, not only cv.")
    print("[read] (1) If post_T* never beats 'whole' -> collapsing time loses nothing here; the "
          "reviewer's 'keep the time course' concern is empirically answered. (2) If 'pre' is at null "
          "-> the effect is a genuine post-stimulus response, not slow drift/arousal (a NEW, strong "
          "control we did not have before). (3) If erp* ~ 0 -> confirms the audited 'ERP contributes 0'.")


if __name__ == '__main__':
    main()
