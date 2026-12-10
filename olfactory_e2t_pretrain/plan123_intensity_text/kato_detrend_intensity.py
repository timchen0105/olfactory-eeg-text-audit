"""
Kato: does 'detrend-then-aggregate' help intensity, and is the intensity Cyc-outlier-driven?
Kato is INTERLEAVED (no odor-level time confound) -> detrending on acquisition order should NOT help.
Intensity is per-odor -> LOO-odor response-matrix + shuffle-text null (same clean method as perfume).
2x2: {raw, detrend on acquisition index} x {all 10 odors, drop Cyc (the intense/unpleasant outlier)}.
"""
import os, sys, numpy as np

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 2 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir)))
# -----------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(PROJECT_ROOT)
from kato_plan1_valence import (list_subjects, load_subject, response_matrix, _rho, h5r, ODOR_ABBR, zscore)
from scipy.stats import rankdata
from joblib import Parallel, delayed
NP = 5000; WK = '700_1200'

def rowwise_spearman(P, T):
    Pr = np.apply_along_axis(rankdata, 1, P); Tr = np.apply_along_axis(rankdata, 1, T)
    Pc = Pr - Pr.mean(1, keepdims=True); Tc = Tr - Tr.mean(1, keepdims=True)
    return (Pc * Tc).sum(1) / (np.sqrt((Pc**2).sum(1) * (Tc**2).sum(1)) + 1e-12)

def _resid(v, t):
    Z = np.vstack([np.ones_like(t), t, t**2]).T
    return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]

def intensity_rho_p(Wlist, s, seed=0):
    rng = np.random.default_rng(seed)
    real = np.nanmean([_rho(W, ok, s) for W, ok in Wlist])
    perms = np.array([rng.permutation(len(s)) for _ in range(NP)]); acc = np.zeros(NP); cnt = 0
    for W, ok in Wlist:
        m = ok & np.isfinite(W @ s)
        if m.sum() < 5: continue
        permd = s[perms]; acc += rowwise_spearman((permd @ W.T)[:, m], permd[:, m]); cnt += 1
    gn = acc / max(cnt, 1)
    return real, gn.mean(), (np.sum(gn >= real) + 1) / (NP + 1)

def main():
    subs = list_subjects()
    grp_int = np.nanmean(h5r('Kato_et_al/ProcData/Perception/RawData/intensity.mat', 'percep'), 0)
    R = Parallel(n_jobs=16)(delayed(load_subject)(s) for s in subs)
    feats = {s: (d[WK], y) for s, d, y in R}
    print(f"[Kato detrend-intensity] {len(subs)} subj | window {WK} | LOO-odor + shuffle-text null\n")
    print(f"{'subset':12s}{'condition':10s}{'intensity rho':>14s}{'shuf-null':>11s}{'p':>8s}")
    ALL10 = list(range(10)); DROPCYC = [i for i in range(10) if ODOR_ABBR[i] != 'Cyc']
    for name, odors in [('ALL 10', ALL10), ('DROP Cyc', DROPCYC)]:
        s = zscore(grp_int[odors])
        for cond, detr in [('raw', False), ('detrend', True)]:
            Wlist = []
            for sub in subs:
                X, y = feats[sub]
                Xu = np.column_stack([_resid(X[:, j], np.arange(len(y), dtype=float)) for j in range(X.shape[1])]) if detr else X
                Wlist.append(response_matrix(Xu, y, odors))
            real, nullm, p = intensity_rho_p(Wlist, s)
            print(f"{name:12s}{cond:10s}{real:>+14.3f}{nullm:>+11.3f}{p:>8.3f}")
        print()
    print("[read] EXPECT: detrend ~= raw (interleaved -> no time confound to remove); and DROP-Cyc collapses "
          "(intensity was the Cyc outlier, not a broad noise-limited signal). Contrast perfume, where detrend "
          "LIFTED intensity (real-but-time-obscured). Kato intensity is outlier-driven, not rescuable.")

if __name__ == '__main__':
    main()
