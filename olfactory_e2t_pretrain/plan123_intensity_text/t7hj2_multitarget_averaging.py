"""
t7hj2 — is PLEASANTNESS a second alignable axis once averaging boosts SNR? (per-trial, subject-matched)
======================================================================================================
t7hj2 is the only dataset with PER-TRIAL, SUBJECT-MATCHED ratings, and it has two of them:
trialinfo col2 = perceived INTENSITY (range 3.30-9.60), col3 = PLEASANTNESS (0.20-5.80). Intensity is
the project's established positive. Pleasantness was previously seen at only +0.049 (p=.021) -- weaker,
and never tested with averaging. Since averaging is a genuine power boost for a single-arm
"does target X have signal" test, this is the right way to ask whether pleasantness is a real second
axis or just noise.

★ THE TEST THAT DECIDES IT — PARTIAL CORRELATION. Intensity and pleasantness ratings are correlated in
almost every olfactory dataset (unpleasant odors are rated more intense; that coupling is exactly what
made Kato's "valence" result collapse to an intensity/Cyc artifact). So a significant pleasantness
result is worthless on its own. We therefore report, at every averaging level:
    rho(pred_pleasantness, pleasantness)                      raw
    rho(pred_pleasantness, pleasantness | intensity)          partial -- the ONLY one that counts
    rho(pred_intensity,    intensity    | pleasantness)       reverse partial -- intensity must survive
If the pleasantness partial goes to ~0 while the intensity partial survives, pleasantness is not a
second axis; it is intensity wearing a different label.

Also tested per target: a NEW 7-rung pleasantness TEXT ladder (unpleasant -> pleasant) alongside the
audited intensity ladder, each with its own shuffled-rating null and a random-code acid, so the
"text vs random" question is answered separately for the new axis rather than assumed.

Pseudo-trials are formed by sorting on the TARGET BEING TESTED (trials of similar pleasantness are
averaged when pleasantness is the target), separately inside train and test of every fold, and the
target becomes the group mean. Regimes cv / detrend / zs / zs_detrend. Pseudo-trial rho is inflated by
construction (target noise is averaged too) so it is a dose-response analysis, not a headline.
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
from t7hj2_intensity_text import load, feats_bp, quantize, LADDER, NRUNG, _resid
from t7hj2_timefreq_features import CODEMAP, D
from scipy.stats import spearmanr, rankdata, ttest_rel, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

ALPHA = 100.0
KS = [1, 2, 3, 4, 6]
NRAND = 10
NNULL = 10
MIN_TEST_PSEUDO = 6
REGIMES = ['cv', 'detrend', 'zs', 'zs_detrend']
PLEASANT_LADDER = [
    "an extremely unpleasant, revolting smell",
    "a quite unpleasant, off-putting smell",
    "a slightly unpleasant smell",
    "a neutral smell, neither pleasant nor unpleasant",
    "a slightly pleasant smell",
    "a quite pleasant, agreeable smell",
    "an extremely pleasant, delightful smell",
]


def partial_spearman(a, b, c):
    """rho(a, b | c) on ranks."""
    ra, rb, rc = rankdata(a), rankdata(b), rankdata(c)
    Z = np.column_stack([np.ones_like(rc), rc])
    resid = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return spearmanr(resid(ra), resid(rb)).correlation


def pseudo(X, y, aux, k):
    """Sort by the TARGET y, average consecutive groups of k. aux is carried along (group-mean)."""
    if k == 1:
        return X, y, aux
    o = np.argsort(y)
    Xs, ys, As = X[o], y[o], aux[o]
    n = len(ys) // k
    if n < 3:
        return None, None, None
    return (np.stack([Xs[i * k:(i + 1) * k].mean(0) for i in range(n)]),
            np.array([ys[i * k:(i + 1) * k].mean() for i in range(n)]),
            np.array([As[i * k:(i + 1) * k].mean() for i in range(n)]))


def run_cell(F, y, aux, od, k, E, axis, E_rands, axis_rands, regime):
    """y = target under test, aux = the other rating (for the partial). -> dict of metrics."""
    splits = ([(np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3), od == H)
               for H in (0, 1, 2)] if regime.startswith('zs')
              else [(np.isin(np.arange(len(y)), tr), np.isin(np.arange(len(y)), te))
                    for tr, te in KFold(5, shuffle=True, random_state=0).split(F)])
    acc = {m: [] for m in ('num', 'num_partial', 'txt_axis', 'rand_axis')}
    for trn, te in splits:
        if trn.sum() < 20 or te.sum() < 8:
            continue
        Xtr, ytr, _ = pseudo(F[trn], y[trn], aux[trn], k)
        Xte, yte, ate = pseudo(F[te], y[te], aux[te], k)
        if Xtr is None or Xte is None or len(yte) < MIN_TEST_PSEUDO or len(ytr) < 15:
            continue
        b = quantize(ytr)
        sc = StandardScaler().fit(Xtr)
        Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
        pn = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, ytr.astype(float)).predict(Zte)).ravel()
        acc['num'].append(spearmanr(pn, yte).correlation)
        acc['num_partial'].append(partial_spearman(pn, yte, ate))
        Pt = Ridge(alpha=ALPHA).fit(Ztr, E[b]).predict(Zte)
        acc['txt_axis'].append(spearmanr(Pt @ axis, yte).correlation)
        rv = []
        for Er, axr in zip(E_rands, axis_rands):
            Pr = Ridge(alpha=ALPHA).fit(Ztr, Er[b]).predict(Zte)
            rv.append(spearmanr(Pr @ axr, yte).correlation)
        acc['rand_axis'].append(np.nanmean(rv))
    if len(acc['num']) < 2:
        return None
    return {m: float(np.nanmean(v)) for m, v in acc.items()}


def run_subject(p, LAD, RND):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs = load(p)
    F = feats_bp(trials, fs)
    r_int = ti[:, 2].astype(float); r_ple = ti[:, 3].astype(float); idx = ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = (np.isfinite(r_int) & np.isfinite(r_ple) & np.isfinite(idx) & (od >= 0)
          & np.isfinite(F).all(1))
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    o = np.argsort(idx[ok])
    F, r_int, r_ple, idx, od = F[ok][o], r_int[ok][o], r_ple[ok][o], idx[ok][o], od[ok][o]
    rng = np.random.default_rng(3131 + sid)
    out = {'corr_int_ple': float(spearmanr(r_int, r_ple).correlation)}
    for regime in REGIMES:
        Fx, ri, rp = F, r_int, r_ple
        if regime.endswith('detrend'):
            Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
            ri = _resid(r_int, idx); rp = _resid(r_ple, idx)
        for tname, y, aux in (('intensity', ri, rp), ('pleasantness', rp, ri)):
            E, axis = LAD[tname]
            for k in KS:
                got = run_cell(Fx, y, aux, od, k, E, axis, RND[0], RND[1], regime)
                if got is None:
                    continue
                for m, v in got.items():
                    out[f'{tname}|{m}|k{k}|{regime}'] = v
                nl = [run_cell(Fx, rng.permutation(y), aux, od, k, E, axis, RND[0], RND[1], regime)
                      for _ in range(NNULL)]
                nl = [x for x in nl if x]
                if nl:
                    for m in got:
                        out[f'NULL|{tname}|{m}|k{k}|{regime}'] = float(
                            np.nanmean([x[m] for x in nl]))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    Ei = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    Ep = enc.encode(PLEASANT_LADDER, normalize_embeddings=True).astype(np.float64)
    LAD = {'intensity': (Ei, (Ei[-1] - Ei[0]) / np.linalg.norm(Ei[-1] - Ei[0])),
           'pleasantness': (Ep, (Ep[-1] - Ep[0]) / np.linalg.norm(Ep[-1] - Ep[0]))}
    rg = np.random.default_rng(999)
    E_rands, axis_rands = [], []
    for _ in range(NRAND):
        Er = rg.standard_normal((NRUNG, 384)); Er /= np.linalg.norm(Er, axis=1, keepdims=True)
        E_rands.append(Er); axis_rands.append((Er[-1] - Er[0]) / np.linalg.norm(Er[-1] - Er[0]))
    adj_i = np.mean([Ei[i] @ Ei[i + 1] for i in range(NRUNG - 1)])
    adj_p = np.mean([Ep[i] @ Ep[i + 1] for i in range(NRUNG - 1)])
    print(f"[t7hj2 multi-target x averaging] {len(subs)} subject files | k = {KS} | "
          f"{NRAND} random codes | {NNULL} shuffled-rating nulls")
    print(f"  ladder adjacent-cos: intensity {adj_i:+.3f}, pleasantness {adj_p:+.3f}\n", flush=True)

    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, LAD, (E_rands, axis_rands))
                                       for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    ip = np.array([RES[s]['corr_int_ple'] for s in SID])
    print(f"\n  usable subjects: {len(SID)}")
    print(f"  ⚠ within-subject Spearman(intensity rating, pleasantness rating) = "
          f"{ip.mean():+.3f}  (|mean| large => the partial is MANDATORY, not optional)")

    def gc(k_):
        v = np.array([RES[s][k_] for s in SID if k_ in RES[s]], float)
        return v[np.isfinite(v)]

    summary = {}
    for tname in ('intensity', 'pleasantness'):
        print("\n" + "=" * 112)
        print(f"  TARGET = {tname}")
        print("=" * 112)
        for regime in REGIMES:
            print(f"\n-- {regime} --")
            print(f"{'k':>4s}{'numeric':>10s}{'null':>8s}{'p':>8s} | "
                  f"{'PARTIAL':>10s}{'p vs 0':>9s} | {'txt-axis':>10s}{'rand-axis':>11s}"
                  f"{'gap':>8s}{'p':>8s}")
            for k in KS:
                v = gc(f'{tname}|num|k{k}|{regime}')
                if not len(v):
                    continue
                nl = gc(f'NULL|{tname}|num|k{k}|{regime}')
                pa = gc(f'{tname}|num_partial|k{k}|{regime}')
                tx = gc(f'{tname}|txt_axis|k{k}|{regime}')
                ra = gc(f'{tname}|rand_axis|k{k}|{regime}')
                pn = ttest_rel(v, nl).pvalue if len(v) == len(nl) else np.nan
                ppa = ttest_1samp(pa, 0).pvalue if len(pa) > 2 else np.nan
                pg = ttest_rel(tx, ra).pvalue if len(tx) == len(ra) else np.nan
                print(f"{k:>4d}{v.mean():>+10.3f}{nl.mean():>+8.3f}{pn:>8.4f} | "
                      f"{pa.mean():>+10.3f}{ppa:>9.4f} | {tx.mean():>+10.3f}{ra.mean():>+11.3f}"
                      f"{tx.mean()-ra.mean():>+8.3f}{pg:>8.4f}")
                summary.setdefault(tname, {}).setdefault(regime, {})[f'k{k}'] = dict(
                    numeric=float(v.mean()), null=float(nl.mean()), p_null=float(pn),
                    partial=float(pa.mean()), p_partial=float(ppa),
                    txt_axis=float(tx.mean()), rand_axis=float(ra.mean()),
                    gap=float(tx.mean() - ra.mean()), p_gap=float(pg))

    print("\n" + "=" * 112)
    print("  ★ VERDICT — does pleasantness survive the partial, and does averaging lift it?")
    print("=" * 112)
    print(f"{'regime':13s}{'k':>4s}{'int raw':>10s}{'int|ple':>10s}{'ple raw':>10s}{'ple|int':>10s}"
          f"{'ple partial p':>15s}")
    for regime in REGIMES:
        for k in KS:
            a = summary.get('intensity', {}).get(regime, {}).get(f'k{k}')
            b = summary.get('pleasantness', {}).get(regime, {}).get(f'k{k}')
            if not a or not b:
                continue
            print(f"{regime:13s}{k:>4d}{a['numeric']:>+10.3f}{a['partial']:>+10.3f}"
                  f"{b['numeric']:>+10.3f}{b['partial']:>+10.3f}{b['p_partial']:>15.4f}")
    json.dump(dict(n_subjects=len(SID), ks=KS, corr_int_ple=float(ip.mean()), summary=summary),
              open(os.path.join(SCR, 't7hj2_multitarget_averaging.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_multitarget_averaging.json")
    print("[read] Pleasantness counts as a SECOND axis only if its PARTIAL (pleasantness | intensity) "
          "is above 0 and RISES with k. If the raw pleasantness rho climbs while the partial stays ~0, "
          "pleasantness is intensity wearing a different label — the same trap that collapsed Kato's "
          "valence result. Intensity's reverse partial (intensity | pleasantness) must survive, which "
          "is what makes intensity the primary axis rather than a shared magnitude factor.")


if __name__ == '__main__':
    main()
