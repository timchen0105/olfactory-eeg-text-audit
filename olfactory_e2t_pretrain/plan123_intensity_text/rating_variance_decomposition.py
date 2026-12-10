"""
WHY did t7hj2's pleasantness axis fail to replicate on fqw2m? A falsifiable explanation.
========================================================================================
RESULT TO EXPLAIN. On fqw2m exp_2 (17 usable subjects, 6 odorants) INTENSITY replicates the t7hj2
finding almost exactly — zs_detrend +0.068 (p=.0034), still +0.059 (p=.0002) after partialling out
broadband magnitude AND both other rating models, and it survives each other axis's model
(+0.065 / +0.079, both p=.001). But PLEASANTNESS is flat (+0.010, p=.59) where t7hj2 gave +0.080
(composite control +0.042, p=.015), and FAMILIARITY does not decode at all (−0.019, ns).

My decoupling account predicted pleasantness WOULD replicate, because fqw2m's intensity-pleasantness
coupling (−0.160) is as low as t7hj2's (−0.037). That prediction failed, so the account is at best
incomplete. This script tests the most likely repair, which is a property of the STIMULUS SET rather
than of the ratings' correlation:

  HYPOTHESIS — a dimension is recoverable only if its variance is WITHIN-odorant.
    t7hj2 uses 3 deliberately NEUTRAL odorants x 2 concentrations, so pleasantness can only vary
    trial-to-trial WITHIN an odorant.
    fqw2m exp_2 uses 6 perceptually diverse odorants, 3 pleasant (linalool, ethyl butyrate,
    2-phenylethanol) vs 3 unpleasant (1-octen-3-ol, octanoic acid, diethyl disulfide), so most
    pleasantness variance sits BETWEEN odorants.
  AND our confound-safe scoring DISCARDS between-odorant variance by construction: leave-one-odorant-
  out with WITHIN-held-odorant scoring compares trials inside a single odorant. (We adopted that
  scoring precisely because pooling across odorants with different offsets is a Simpson's-paradox
  trap.) So a dimension whose variance is between-odorant is invisible to the only scoring we trust
  — not absent from the brain, but unmeasurable under a confound-safe protocol.

PREDICTION, stated before running: t7hj2 pleasantness should be mostly WITHIN-odorant variance,
fqw2m pleasantness mostly BETWEEN-odorant, and intensity should be substantially within-odorant in
BOTH (which is why intensity replicates). If instead fqw2m pleasantness is also mostly within-odorant,
this explanation is wrong and the non-replication is a real inconsistency that must be reported as
such.

Metric: per subject and per dimension, the proportion of total rating variance that is between-odorant
(an ICC-style ratio, eta^2 of odorant identity). Low eta^2 = variance lives within odorants = the
protocol can see it.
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
import sys
SCR = SCRIPT_DIR
sys.path.insert(0, SCR)
from fqw2m_loader import list_subjects as fq_list, load_subject as fq_load
from t7hj2_intensity_text import load as t7_load
from t7hj2_timefreq_features import CODEMAP, D as T7DIR
from scipy.stats import ttest_ind


def eta2_between(y, g):
    """Proportion of variance in y explained by group g (odorant identity)."""
    y = np.asarray(y, float); g = np.asarray(g)
    m = np.isfinite(y)
    y, g = y[m], g[m]
    if len(y) < 10 or np.std(y) < 1e-9:
        return np.nan
    gm = y.mean()
    ss_tot = ((y - gm) ** 2).sum()
    ss_bet = sum(((y[g == u].mean() - gm) ** 2) * (g == u).sum() for u in np.unique(g))
    return float(ss_bet / (ss_tot + 1e-12))


def main():
    rows = {}

    # ---------------- t7hj2: 3 odorants x 2 concentrations, deliberately neutral ---------------
    subs = sorted(glob.glob(os.path.join(T7DIR, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    t7 = {'intensity': [], 'pleasantness': []}
    for p in subs:
        try:
            _, ti, _ = t7_load(p)
        except Exception:
            continue
        od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
        ok = od >= 0
        if ok.sum() < 40:
            continue
        t7['intensity'].append(eta2_between(ti[ok, 2], od[ok]))
        t7['pleasantness'].append(eta2_between(ti[ok, 3], od[ok]))
    rows['t7hj2 (3 neutral odorants x 2 conc)'] = t7

    # ---------------- fqw2m exp_2: 6 perceptually diverse odorants ----------------------------
    fq = {'intensity': [], 'familiarity': [], 'pleasantness': []}
    for sd in fq_list(2):
        try:
            d = fq_load(sd)
        except Exception:
            continue
        for k in fq:
            fq[k].append(eta2_between(d[k], d['odor']))
    rows['fqw2m exp_2 (6 diverse odorants)'] = fq

    print("★ BETWEEN-ODORANT share of rating variance (eta^2). "
          "LOW = variance lives WITHIN odorants = visible to our confound-safe scoring.\n")
    print(f"{'dataset':38s}{'dimension':14s}{'mean eta2':>11s}{'median':>9s}{'n':>5s}"
          f"{'  within-odorant share':>22s}")
    out = {}
    for ds, dd in rows.items():
        for dim, v in dd.items():
            v = np.array(v, float); v = v[np.isfinite(v)]
            if not len(v):
                continue
            print(f"{ds:38s}{dim:14s}{v.mean():>11.3f}{np.median(v):>9.3f}{len(v):>5d}"
                  f"{1 - v.mean():>22.3f}")
            out.setdefault(ds, {})[dim] = dict(mean_eta2=float(v.mean()),
                                               median=float(np.median(v)), n=int(len(v)))
        print()

    a = np.array([x for x in rows['t7hj2 (3 neutral odorants x 2 conc)']['pleasantness']
                  if np.isfinite(x)])
    b = np.array([x for x in rows['fqw2m exp_2 (6 diverse odorants)']['pleasantness']
                  if np.isfinite(x)])
    ai = np.array([x for x in rows['t7hj2 (3 neutral odorants x 2 conc)']['intensity']
                   if np.isfinite(x)])
    bi = np.array([x for x in rows['fqw2m exp_2 (6 diverse odorants)']['intensity']
                   if np.isfinite(x)])
    print("=" * 96)
    print("  VERDICT")
    print("=" * 96)
    print(f"  PLEASANTNESS between-odorant share: t7hj2 {a.mean():.3f} vs fqw2m {b.mean():.3f}  "
          f"(t-test p={ttest_ind(a, b, equal_var=False).pvalue:.4f})")
    print(f"  INTENSITY    between-odorant share: t7hj2 {ai.mean():.3f} vs fqw2m {bi.mean():.3f}  "
          f"(t-test p={ttest_ind(ai, bi, equal_var=False).pvalue:.4f})")
    supported = b.mean() > a.mean() and ttest_ind(a, b, equal_var=False).pvalue < 0.05
    print(f"\n  Hypothesis {'SUPPORTED' if supported else 'NOT supported'}: fqw2m pleasantness is "
          f"{'mostly BETWEEN-odorant, so within-odorant scoring cannot see it' if supported else 'NOT more between-odorant than t7hj2 — the non-replication is a real inconsistency'}.")
    if supported:
        print("  ⇒ Design principle for the paper: a perceptual dimension is recoverable under a")
        print("    confound-safe protocol only if it varies WITHIN odorant. Perceptually diverse")
        print("    stimulus sets push valence variance BETWEEN odorants, where leave-one-odorant-out")
        print("    scoring must discard it. Neutral odorants x graded concentration is the design")
        print("    that keeps a second axis measurable.")
    json.dump(out, open(os.path.join(SCR, 'rating_variance_decomposition.json'), 'w'), indent=2)
    print(f"\n[saved] rating_variance_decomposition.json")


if __name__ == '__main__':
    main()
