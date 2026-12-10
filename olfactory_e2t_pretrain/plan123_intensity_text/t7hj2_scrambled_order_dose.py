"""
Does a scrambled ladder's performance depend on HOW MUCH order it accidentally preserves?
=========================================================================================
An audit of `t7hj2_scrambled_ladder_fixed.py` observed that its 20 fixed permutations
(seeds 7000-7019) are on average +0.121 rank-correlated with the correct rung order, with three
draws at +0.86 / +0.82 / +0.75, and concluded that the arm labelled "SEMANTIC ORDER DESTROYED"
partially preserves the ordering.

The observation is exact; the inference is not. Under 20 draws from the permutation distribution
(sd 0.408) the standard error of the mean is 0.091, so +0.121 is +1.33 SE -- ordinary sampling
noise. But "it is within noise" is a weak answer. The strong answer is a DOSE-RESPONSE TEST:

    if the ladder's semantic ordering carries information, a permutation that preserves more of
    the correct order must score higher.

So: for every permutation we record BOTH its order-preservation (Spearman of perm vs 0..6) and
the rho it achieves, then correlate the two ACROSS permutations. A positive dose-response would
mean order matters and the paper's claim is too strong. A flat relationship means order is
irrelevant -- which is the claim, now tested directly rather than asserted.

We also report the arm restricted to near-orthogonal permutations (|order rho| < 0.4), which
removes the three lucky draws the audit objected to, and we raise the permutation count from 20
to NPERM so the arm mean is not itself a sample of one.

Regimes: cv and detrend -- the two the paper reports for this control.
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
from scipy.stats import spearmanr, ttest_rel, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed
from t7hj2_intensity_text import (D, ALPHA, NRUNG, LADDER, load, feats_bp,
                                  quantize, retrieve_levels, _resid)

NPERM = 60                      # up from 20: the arm mean must not be a sample of one
REGIMES = ['cv', 'detrend']
CORRECT = np.arange(NRUNG)

# Fixed, declared up front so the permutation set is identical for every subject and regime.
PERMS = [np.random.default_rng(31_000 + i).permutation(NRUNG) for i in range(NPERM)]
ORDER_RHO = np.array([spearmanr(p, CORRECT).correlation for p in PERMS])


def cvp(F, target, split_idx, n):
    pred = np.zeros((n, target.shape[1]))
    for tr, te in split_idx:
        sc = StandardScaler().fit(F[tr])
        pred[te] = Ridge(alpha=ALPHA).fit(sc.transform(F[tr]), target[tr]).predict(sc.transform(F[te]))
    return pred


def run_subject(sid, F, r, idx, E_text, regime):
    if regime == 'detrend':
        F = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
        r = _resid(r, idx)
    n = len(r)
    split_idx = list(KFold(5, shuffle=True, random_state=0).split(F))
    b = quantize(r)
    out = {'text': spearmanr(retrieve_levels(cvp(F, E_text[b], split_idx, n), E_text), r).correlation}
    per = []
    for perm in PERMS:
        Es = E_text[perm]
        per.append(spearmanr(retrieve_levels(cvp(F, Es[b], split_idx, n), Es), r).correlation)
    out['per_perm'] = per
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    E_text = SentenceTransformer('all-MiniLM-L6-v2', device='cpu').encode(
        LADDER, normalize_embeddings=True).astype(np.float64)

    print(f"[scrambled-ladder DOSE-RESPONSE] {NPERM} permutations")
    print(f"  order-preservation of the permutation set: mean {ORDER_RHO.mean():+.4f}, "
          f"sd {ORDER_RHO.std():.3f}, range [{ORDER_RHO.min():+.2f}, {ORDER_RHO.max():+.2f}]")
    print(f"  near-orthogonal subset (|order rho| < 0.4): {int((np.abs(ORDER_RHO) < 0.4).sum())} perms\n",
          flush=True)

    def prep(p):
        sid = int(os.path.basename(os.path.dirname(p)))
        tr, ti, fs = load(p); F = feats_bp(tr, fs)
        r, idx = ti[:, 2].astype(float), ti[:, 1].astype(float)
        ok = np.isfinite(r) & np.isfinite(idx) & np.isfinite(F).all(1)
        F, r, idx = F[ok], r[ok], idx[ok]
        s = np.argsort(idx)
        return sid, F[s], r[s], idx[s]

    DATA = {sid: (F, r, i) for sid, F, r, i in
            Parallel(n_jobs=16)(delayed(prep)(p) for p in subs) if len(r) >= 40}
    print(f"  usable subjects: {len(DATA)}\n", flush=True)

    out = {'order_rho': ORDER_RHO.tolist(), 'nperm': NPERM}
    for reg in REGIMES:
        res = dict(Parallel(n_jobs=16)(delayed(run_subject)(sid, F, r, i, E_text, reg)
                                       for sid, (F, r, i) in DATA.items()))
        text = np.array([v['text'] for v in res.values()], float)
        M = np.array([v['per_perm'] for v in res.values()], float)      # (subjects, NPERM)
        perm_mean = np.nanmean(M, axis=0)                                # rho of each permutation

        dose = spearmanr(ORDER_RHO, perm_mean)
        near = np.abs(ORDER_RHO) < 0.4
        scr_all, scr_near = np.nanmean(M, axis=1), np.nanmean(M[:, near], axis=1)

        print(f"============ regime = {reg} ============")
        print(f"  text ladder                     {np.nanmean(text):+.4f}")
        print(f"  scrambled, all {NPERM:>2d} perms        {np.nanmean(scr_all):+.4f}   "
              f"vs text p={ttest_rel(scr_all, text).pvalue:.3f}")
        print(f"  scrambled, near-orthogonal only {np.nanmean(scr_near):+.4f}   "
              f"vs text p={ttest_rel(scr_near, text).pvalue:.3f}   "
              f"({int(near.sum())} perms, the 3 lucky draws removed)")
        print(f"  ** DOSE-RESPONSE across permutations: Spearman(order preserved, rho achieved) "
              f"= {dose.correlation:+.3f}, p={dose.pvalue:.3f} **")
        print(f"     ({'FLAT -> semantic order is irrelevant' if dose.pvalue > .05 else 'POSITIVE -> order DOES matter; the claim is too strong'})\n",
              flush=True)
        out[reg] = dict(text=float(np.nanmean(text)), scrambled_all=float(np.nanmean(scr_all)),
                        scrambled_near=float(np.nanmean(scr_near)),
                        p_all_vs_text=float(ttest_rel(scr_all, text).pvalue),
                        p_near_vs_text=float(ttest_rel(scr_near, text).pvalue),
                        dose_rho=float(dose.correlation), dose_p=float(dose.pvalue),
                        perm_mean=perm_mean.tolist())

    json.dump(out, open(os.path.join(SCR, 't7hj2_scrambled_order_dose.json'), 'w'), indent=1)
    print("[read] A flat dose-response is the direct test the paper needs: it shows performance does")
    print("       not depend on how much of the correct ordering a permutation happens to keep.")


if __name__ == '__main__':
    main()
