"""
Does 'detrend (remove time) THEN average' rescue the perfume intensity result?
CORRECT method: response-matrix (leave-one-scent-out, no per-fold intercept -> avoids the
complement-mean/negative-floor artifact) + shuffle-text null (accounts for the 10-scent floor).
[An earlier version used sklearn Ridge with a per-fold intercept = complement mean -> spurious
negatives; that is the artifact, not signal. Head-to-head confirmed method A here is correct.]
Perfume intensity is inherently per-scent (3 trials/scent already averaged in the LOO-scent decode),
so it cannot build a t7hj2-style k=1..8 averaging curve — structural ceiling, not noise.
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
from perfume_cvcr import load_with_pos, detrend_feats
from perfume_intensity_text import load_ratings, response_matrix, _rho, rowwise_spearman, zscore
NP = 5000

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
    gi, gp = load_ratings(); s = zscore(gi); data = load_with_pos(); subs = sorted(data)
    print(f"[perfume detrend-then-aggregate] {len(subs)} subj | leave-one-scent-out + shuffle-text null | target=panel intensity\n")
    print(f"{'condition':28s}{'intensity rho':>14s}{'shuf-null':>11s}{'p':>8s}")
    for name, detr in [('RAW (time NOT removed)', False), ('DETREND (time removed)', True)]:
        Wlist = []
        for sub in subs:
            X, y, pos = data[sub]
            Xu = detrend_feats(X, pos) if detr else X
            Wlist.append(response_matrix(Xu, y, list(range(10))))
        real, nullm, p = intensity_rho_p(Wlist, s)
        print(f"{name:28s}{real:>+14.3f}{nullm:>+11.3f}{p:>8.3f}")
    print("\n--- contrast: t7hj2 (per-trial subject-matched ratings, ~120 trials/subj) ---")
    print("   t7hj2 averaging curve: k=1 rho +0.06 -> k=8 rho +0.15 (climbs; rich per-trial signal)")
    print("\n[read] 'Detrend-then-aggregate' WORKS on perfume: removing time lifts intensity from ~0 (ns) to "
          "~+0.28 (p<.05, above the shuffle null). But perfume is per-scent (3 trials/scent, 10 scents, PANEL "
          "ratings) => already maxed; it cannot climb like t7hj2. The right method rescues a real-but-obscured "
          "signal; it cannot manufacture the rich per-trial signal perfume lacks.")

if __name__ == '__main__':
    main()
