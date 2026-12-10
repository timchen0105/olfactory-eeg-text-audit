"""
fqw2m — test pleasantness where its variance ACTUALLY LIVES (between odorants).
==============================================================================
The variance decomposition showed why pleasantness failed to replicate on fqw2m: 66% of its variance
is BETWEEN odorants there (vs 33% on t7hj2), and our confound-safe within-held-odorant scoring
discards between-odorant variance by construction. Intensity, whose between-odorant share is
identical across the two datasets (0.436 vs 0.437), replicated in both — which is what makes the
explanation credible rather than convenient.

But "our protocol cannot see it" is NOT "it is not there". This script asks the complementary
question that the within-block protocol structurally cannot: **can EEG place an UNSEEN odorant on
the pleasantness scale?** That uses exactly the variance the other analysis throws away.

WHY THIS IS LEGITIMATE HERE AND WAS NOT ON PERFUME/EegDot. Between-odorant analyses are normally
poisoned by the block/time confound — on perfume EEG predicts acquisition position at rho +0.773,
and on EegDot one block per odor makes time == odor. fqw2m is INTERLEAVED and its confound gate was
already passed (adjacent-same-odor 0.015 vs chance 0.167; predicting odor from acquisition index
alone = 0.006 vs chance 0.167; 0/20 subjects above chance). So for fqw2m, and only for fqw2m among
the per-odor-capable datasets, the between-odorant question is confound-clean.

Method: per subject, leave-one-ODORANT-out response matrix W (no per-fold intercept, so no
complement-mean floor), predicted = W @ s for any per-odorant target s, and free shuffle-target
nulls via matrix-vector products. Targets = per-odorant mean intensity / familiarity / pleasantness,
plus a random acid. Reported raw and with acquisition-index detrending.

READING: if pleasantness decodes BETWEEN odorants here, the two datasets are consistent — each shows
pleasantness in the place where that dataset put its variance — and the honest claim becomes
"pleasantness is recoverable, at the level at which it varies". If it is null here too, then
pleasantness simply is not decodable in fqw2m and the t7hj2 second axis stands on one dataset only,
which must be stated as such.
"""
import os, json, warnings, numpy as np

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
from fqw2m_loader import list_subjects, load_subject
from t7hj2_intensity_text import _resid
from scipy.stats import spearmanr, rankdata
from joblib import Parallel, delayed

ALPHA = 100.0
NPERM = 5000
DIMS = ['intensity', 'familiarity', 'pleasantness']


def response_matrix(X, y, odors):
    n = len(odors); W = np.zeros((n, n)); ok = np.ones(n, bool)
    for oi, o in enumerate(odors):
        te = y == o
        tr = np.isin(y, [x for x in odors if x != o])
        if te.sum() < 3 or tr.sum() < 20:
            ok[oi] = False; continue
        Xtr = X[tr]; mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
        Z = (Xtr - mu) / sd
        xte = ((X[te] - mu) / sd).mean(0)
        d = Z.shape[1]
        g = (np.linalg.solve(Z.T @ Z + ALPHA * np.eye(d), Z.T)).T @ xte
        ytr = y[tr]
        for jj, j in enumerate(odors):
            if j != o:
                W[oi, jj] = g[ytr == j].sum()
    return W, ok


def _rho(W, ok, s):
    p = W @ s; m = ok & np.isfinite(p)
    return spearmanr(p[m], s[m]).correlation if m.sum() >= 4 else np.nan


def rowwise_spearman(P, T):
    Pr = np.apply_along_axis(rankdata, 1, P); Tr = np.apply_along_axis(rankdata, 1, T)
    Pc = Pr - Pr.mean(1, keepdims=True); Tc = Tr - Tr.mean(1, keepdims=True)
    return (Pc * Tc).sum(1) / (np.sqrt((Pc ** 2).sum(1) * (Tc ** 2).sum(1)) + 1e-12)


def group_test(Ws, s, perms):
    real = np.nanmean([_rho(W, ok, s) for W, ok in Ws])
    if not np.isfinite(real):
        return np.nan, np.nan, np.nan            # never compute a p for a non-finite statistic
    permd = s[perms]; acc = np.zeros(len(perms)); cnt = 0
    for W, ok in Ws:
        m = ok & np.isfinite(W @ s)
        if m.sum() < 4:
            continue
        acc += rowwise_spearman((permd @ W.T)[:, m], permd[:, m]); cnt += 1
    gn = acc / max(cnt, 1)
    return float(real), float(gn.mean()), float((np.sum(gn >= real) + 1) / (len(perms) + 1))


def prep(sd, detrend):
    try:
        d = load_subject(sd)
    except Exception:
        return None
    F = d['F']
    R = {k: d[k].astype(float) for k in DIMS}
    keep = np.isfinite(F).all(1) & np.isfinite(d['acq'])
    for v in R.values():
        keep &= np.isfinite(v)
    F, acq, od = F[keep], d['acq'][keep], d['odor'][keep]
    R = {k: v[keep] for k, v in R.items()}
    if len(od) < 40 or len(np.unique(od)) < 5:
        return None
    if detrend:
        F = np.column_stack([_resid(F[:, j], acq) for j in range(F.shape[1])])
        R = {k: _resid(v, acq) for k, v in R.items()}
    odors = sorted(np.unique(od))
    tgt = {k: np.array([np.nanmean(v[od == o]) for o in odors]) for k, v in R.items()}
    W, ok = response_matrix(F, od, odors)
    return W, ok, tgt, len(odors)


def main():
    subs = list_subjects(2)
    print(f"[fqw2m between-odorant] {len(subs)} subject folders | leave-one-ODORANT-out | "
          f"{NPERM} shuffle-target perms")
    print("  (fqw2m is interleaved + confound-gate PASSED, so the between-odorant question is "
          "confound-clean here — unlike perfume/EegDot)\n", flush=True)
    rng = np.random.default_rng(0)
    out = {}
    for detrend in (False, True):
        R = Parallel(n_jobs=16)(delayed(prep)(s, detrend) for s in subs)
        R = [x for x in R if x]
        if not R:
            print("  no usable subjects"); continue
        n = R[0][3]
        Ws = [(W, ok) for W, ok, _, _ in R]
        perms = np.array([rng.permutation(n) for _ in range(NPERM)])
        zs = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) + 1e-12)
        # per-odorant targets are averaged across subjects (a group target, like Kato's panel)
        tg = {k: zs(np.nanmean([t[k] for _, _, t, _ in R], axis=0)) for k in DIMS}
        tg['RANDOM_acid'] = zs(rng.standard_normal(n))
        tag = 'DETREND' if detrend else 'RAW'
        print("=" * 88)
        print(f"  {tag}   |   {len(R)} subjects, {n} odorants   |   Bonferroni p < {0.05/3:.4f}")
        print("=" * 88)
        print(f"{'target':18s}{'rho':>10s}{'shuf-null':>12s}{'p':>10s}")
        for k, s in tg.items():
            real, nul, p = group_test(Ws, s, perms)
            if not np.isfinite(real):
                print(f"{k:18s}{'--':>10s}"); continue
            star = '*' if p < 0.05 / 3 else (':' if p < .05 else ' ')
            print(f"{k:18s}{real:>+10.3f}{nul:>+12.3f}{p:>10.4f}{star}")
            out.setdefault(tag, {})[k] = dict(rho=real, null=nul, p=p)
        print()
    json.dump(out, open(os.path.join(SCR, 'fqw2m_between_odorant.json'), 'w'), indent=2)
    print("[saved] fqw2m_between_odorant.json")
    print("[read] If pleasantness decodes here, the t7hj2 / fqw2m 'non-replication' dissolves: each "
          "dataset shows pleasantness at the level where that dataset placed its variance "
          "(within-odorant for t7hj2's neutral set, between-odorant for fqw2m's diverse set). If it "
          "is null here too, the second axis rests on t7hj2 alone and must be reported that way.")


if __name__ == '__main__':
    main()
