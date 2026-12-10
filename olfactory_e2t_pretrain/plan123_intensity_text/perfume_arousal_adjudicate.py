"""
Is perfume AROUSAL a real result, or 1-of-8 noise? Adjudicated properly.
========================================================================
I dismissed it too fast. The reasons it deserves a real test:
  * It is the ONLY one of the 8 panel scales that is positive under WITHIN-RUN, the leakage-proof
    gold standard — there pleasantness is −0.255, true intensity +0.010, and the other five are
    negative.
  * It shows the full "real but time-obscured" signature: RAW +0.041 (ns) → CVCR +0.275 (p=.027)
    → WITHIN-RUN +0.235 (p=.039). Noise does not usually walk in that direction.
  * It is theoretically expected, not incidental: this project's most robust cross-dataset finding is
    that the reliable neural geometry is RESPONSE MAGNITUDE, and 昏昏欲睡 v.s. 精神奕奕 is plausibly
    the psychological read-out of exactly that.
  * It was not cherry-picked from 8 post hoc — the +0.235 already existed (mislabelled as
    "intensity") before the 8-scale sweep was written.
And the reason my dismissal was statistically wrong: **Bonferroni over 8 assumes the 8 tests are
INDEPENDENT.** They are eight semantic-differential scales rated on the same 10 scents by the same
panel; they are strongly correlated, so Bonferroni is badly over-conservative here.

THREE ADJUDICATING TESTS:
  1. HOW MANY INDEPENDENT TESTS ARE THERE REALLY? Correlation matrix of the 8 scales + the effective
     number of independent dimensions (Li & Ji eigenvalue method). Bonferroni should use THAT, not 8.
  2. MAX-STATISTIC PERMUTATION — the correct family-wise correction under correlation. For each
     permutation of the scent↔rating assignment, take the LARGEST rho across all 8 scales; the
     corrected p for arousal is the fraction of permutations whose maximum reaches the observed
     value. This automatically accounts for however correlated the scales are, with no independence
     assumption.
  3. IS AROUSAL JUST MAGNITUDE UNDER ANOTHER NAME? Report the rating-level correlation between
     arousal and intensity, and the partial rho(pred_arousal, arousal | intensity). If arousal
     survives partialling out intensity it is a distinct affective axis; if it collapses, the honest
     claim is that perfume reproduces the project's magnitude finding via the arousal scale — which
     would still be informative, but is a different statement.

All three run under WITHIN-RUN only (2 runs × 5 scents, position held ~constant); RAW and CVCR are
reported alongside purely to show the time-obscured progression.
"""
import os, sys, re, json, warnings, numpy as np, pandas as pd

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
sys.path.insert(0, SCR); os.chdir(PROJECT_ROOT)
from perfume_intensity_text import response_matrix, _rho, rowwise_spearman, SCENTS, zscore
from perfume_cvcr import load_with_pos, detrend_feats
from perfume_all_text_targets import load_all_scales, SCALE_EN
from scipy.stats import spearmanr, rankdata

NPERM = 20000
RUNS = ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9])


def within_run_rho(data, subs, sv_full, detr=False):
    """Mean within-run leave-one-scent-out rho for a per-scent target."""
    vals = []
    for s in subs:
        X, y, pos = data[s]
        Xc = detrend_feats(X, pos) if detr else X
        for run in RUNS:
            W, ok = response_matrix(Xc, y, run)
            vals.append(_rho(W, ok, zscore(sv_full[run])))
    return float(np.nanmean(vals))


def within_run_null_maxstat(data, subs, targets, nperm, seed=0):
    """Family-wise MAX-statistic null: per permutation, the largest rho across ALL scales."""
    rng = np.random.default_rng(seed)
    Ws = []
    for s in subs:
        X, y, pos = data[s]
        for run in RUNS:
            W, ok = response_matrix(X, y, run)
            Ws.append((W, ok, run))
    T = np.stack([targets[k] for k in targets])                     # (n_scales, 10)
    perms = np.array([rng.permutation(5) for _ in range(nperm)])
    per_scale = np.zeros((len(targets), nperm))
    for si in range(T.shape[0]):
        acc = np.zeros(nperm); cnt = 0
        for W, ok, run in Ws:
            sv = zscore(T[si][run])
            m = ok & np.isfinite(W @ sv)
            if m.sum() < 4:
                continue
            pd_ = sv[perms]
            acc += rowwise_spearman((pd_ @ W.T)[:, m], pd_[:, m]); cnt += 1
        per_scale[si] = acc / max(cnt, 1)
    return per_scale.max(axis=0), per_scale                          # max across scales, per perm


def eff_num_tests(C):
    """Li & Ji (2005) effective number of independent tests from the correlation matrix."""
    ev = np.abs(np.linalg.eigvalsh(C))
    return float(sum((ev >= 1).astype(float) + (ev - np.floor(ev)) * (ev > 0)))


def main():
    data = load_with_pos(); subs = sorted(data)
    scales = load_all_scales()
    names = [k for k in SCALE_EN if k in scales]
    M = np.stack([scales[k] for k in names])                         # (8, 10)

    print(f"[perfume AROUSAL adjudication] {len(subs)} subjects | {len(names)} scales | "
          f"{NPERM} max-stat permutations\n")
    print("=" * 92)
    print("  1. HOW CORRELATED ARE THE 8 SCALES?  (Bonferroni/8 is only valid if they are independent)")
    print("=" * 92)
    C = np.corrcoef(M)
    print(f"{'':16s}" + "".join(f"{n[:7]:>9s}" for n in names))
    for i, n in enumerate(names):
        print(f"{n[:15]:16s}" + "".join(f"{C[i, j]:>+9.2f}" for j in range(len(names))))
    meff = eff_num_tests(C)
    print(f"\n  mean |r| off-diagonal = {np.abs(C[~np.eye(len(names), dtype=bool)]).mean():.3f}")
    print(f"  effective independent tests (Li & Ji) = {meff:.2f}  of {len(names)}")
    print(f"  ⇒ correct family-wise threshold ≈ 0.05/{meff:.2f} = {0.05/meff:.4f}"
          f"  (not 0.05/8 = {0.05/len(names):.4f})")

    print("\n" + "=" * 92)
    print("  2. WITHIN-RUN rho for every scale, with the MAX-STATISTIC family-wise p")
    print("=" * 92)
    real = {k: within_run_rho(data, subs, scales[k]) for k in names}
    maxnull, per_scale = within_run_null_maxstat(data, subs, {k: scales[k] for k in names}, NPERM)
    print(f"{'scale':18s}{'within-run rho':>16s}{'uncorrected p':>15s}{'MAX-STAT p':>13s}{'verdict':>12s}")
    out = {}
    for i, k in enumerate(names):
        r = real[k]
        p_unc = (np.sum(per_scale[i] >= r) + 1) / (NPERM + 1)
        p_fw = (np.sum(maxnull >= r) + 1) / (NPERM + 1)
        v = 'PASSES' if p_fw < 0.05 else ('trend' if p_unc < 0.05 else '')
        print(f"{k:18s}{r:>+16.3f}{p_unc:>15.4f}{p_fw:>13.4f}{v:>12s}")
        out[k] = dict(rho=r, p_uncorrected=float(p_unc), p_maxstat=float(p_fw))

    print("\n" + "=" * 92)
    print("  3. IS AROUSAL JUST MAGNITUDE/INTENSITY UNDER ANOTHER NAME?")
    print("=" * 92)
    ar, it = scales['AROUSAL'], scales['intensity']
    print(f"  rating-level Spearman(arousal, intensity) across the 10 scents = "
          f"{spearmanr(ar, it).correlation:+.3f}")
    # partial: residualise both the predicted arousal and true arousal on intensity, within run
    vals_raw, vals_par = [], []
    for s in subs:
        X, y, pos = data[s]
        for run in RUNS:
            W, ok = response_matrix(X, y, run)
            a, i_ = zscore(ar[run]), zscore(it[run])
            p = W @ a
            m = ok & np.isfinite(p)
            if m.sum() < 4:
                continue
            vals_raw.append(spearmanr(p[m], a[m]).correlation)
            Z = np.column_stack([np.ones(m.sum()), rankdata(i_[m])])
            res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
            vals_par.append(spearmanr(res(rankdata(p[m])), res(rankdata(a[m]))).correlation)
    print(f"  arousal within-run rho                = {np.nanmean(vals_raw):+.3f}")
    print(f"  arousal | intensity  (partial)        = {np.nanmean(vals_par):+.3f}")
    out['arousal_partial_intensity'] = float(np.nanmean(vals_par))
    out['rating_corr_arousal_intensity'] = float(spearmanr(ar, it).correlation)
    out['m_eff'] = meff

    print("\n" + "=" * 92)
    print("  VERDICT")
    print("=" * 92)
    a_fw = out['AROUSAL']['p_maxstat']
    print(f"  arousal: rho={out['AROUSAL']['rho']:+.3f}, uncorrected p={out['AROUSAL']['p_uncorrected']:.4f}, "
          f"MAX-STAT family-wise p={a_fw:.4f}")
    if a_fw < 0.05:
        print("  ⇒ SURVIVES a correlation-aware family-wise correction. My 'one-of-eight is chance'")
        print("    dismissal was wrong; this is a real effect on perfume and should be reported.")
    else:
        print("  ⇒ does NOT survive the correlation-aware family-wise correction either, so the")
        print("    dismissal stands on better grounds than Bonferroni — but state the correct reason.")
    print("  Then read line 3: if the partial collapses, arousal is perfume's version of the")
    print("  project-wide RESPONSE-MAGNITUDE finding rather than an independent affective axis.")
    json.dump(out, open(os.path.join(SCR, 'perfume_arousal_adjudicate.json'), 'w'), indent=2)
    print(f"\n[saved] perfume_arousal_adjudicate.json")


if __name__ == '__main__':
    main()
