"""
Adjudicate: is Kato's drop-Cyc intensity signal a GRADED late component (real) or an
ISOLATED spike (noise)? Compute intensity-target LOO-odor rho + shuffle-null p across
ALL 5 windows, for both ALL-10 and DROP-Cyc. A real late olfactory component should rise
smoothly into the late window AND keep the trend after dropping Cyc; a lucky pick shows a
lone 700-1200 spike that vanishes off-window once Cyc is gone.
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
from kato_plan1_valence import (list_subjects, load_subject, response_matrix, _rho, h5r,
                                ODOR_ABBR, zscore, WINDOWS)
from scipy.stats import rankdata
from joblib import Parallel, delayed
NP = 5000

def rowwise_spearman(P, T):
    Pr = np.apply_along_axis(rankdata, 1, P); Tr = np.apply_along_axis(rankdata, 1, T)
    Pc = Pr - Pr.mean(1, keepdims=True); Tc = Tr - Tr.mean(1, keepdims=True)
    return (Pc * Tc).sum(1) / (np.sqrt((Pc**2).sum(1) * (Tc**2).sum(1)) + 1e-12)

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
    feats = {s: (d, y) for s, d, y in R}
    print(f"[Kato intensity WINDOW PROFILE] {len(subs)} subj | LOO-odor + shuffle-text null (raw; interleaved so detrend is a no-op)\n")
    ALL10 = list(range(10)); DROPCYC = [i for i in range(10) if ODOR_ABBR[i] != 'Cyc']
    for name, odors in [('ALL 10', ALL10), ('DROP Cyc', DROPCYC)]:
        s = zscore(grp_int[odors])
        print(f"===================  {name}  ===================")
        print(f"{'window(ms)':>12s}{'intensity rho':>14s}{'shuf-null':>11s}{'p':>8s}")
        for (wa, wb) in WINDOWS:
            wk = f'{wa}_{wb}'
            Wlist = [response_matrix(feats[s][0][wk], feats[s][1], odors) for s in subs]
            real, nullm, p = intensity_rho_p(Wlist, zscore(grp_int[odors]) if False else s)
            star = ' *' if p < 0.05 else ''
            print(f"{f'[{wa},{wb}]':>12s}{real:>+14.3f}{nullm:>+11.3f}{p:>8.3f}{star}")
        print()
    print("[read] GRADED + late-rising, surviving drop-Cyc = supports a real late component. "
          "Lone 700-1200 spike that dies elsewhere once Cyc is dropped = lucky window pick.")

if __name__ == '__main__':
    main()
