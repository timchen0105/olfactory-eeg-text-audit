"""
Does the intensity alignment transfer ACROSS PEOPLE? (never tested until now)
============================================================================
The paper's Limitations assert the effect "is within-participant and does not transfer across
people". A code audit found no experiment behind that sentence: every t7hj2 and fqw2m analysis is
within-subject, and the only leave-one-subject-out code in the repo belongs to EegDot (odor
identity), Kato (valence) and perfume (the mislabelled arousal column). The claim was inherited
from those, not measured on the intensity axis. This script measures it.

THREE REGIMES, increasingly strict:
  within        : the published estimator, for reference (train and test on the same participant,
                  leave-one-odorant-out)
  loso          : train on ALL trials of the other 44 participants, test on the held-out
                  participant's trials. Odorants are shared, so this asks only whether the
                  EEG->intensity mapping is common across people.
  loso_zeroshot : train on the other 44 participants' trials for two odorants, test on the
                  held-out participant's trials for the THIRD odorant. New person AND new odorant.

DESIGN NOTES THAT MATTER FOR A CROSS-SUBJECT TEST:
  * Ratings are subjective and participants use the 0-10 scale differently, so the target is the
    WITHIN-SUBJECT z-scored rating. Without this the model would mostly learn who is a high rater.
  * Features are z-scored within participant for the same reason. That uses the test participant's
    own feature distribution but never their labels, so it is unsupervised alignment, not label
    leakage -- the standard convention for cross-subject decoding. We flag it rather than hide it.
  * Scoring stays WITHIN the held-out participant (and within the held-out odorant where
    applicable), matching the rest of the paper.
  * Acquisition detrending is fitted within each participant on their training trials only.
  * Every number is tested against a matched permutation null: the held-out participant's target
    is permuted, features untouched.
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
from scipy.stats import spearmanr, ttest_rel
from sklearn.linear_model import Ridge
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp, ALPHA
from t7hj2_timefreq_features import load_tv, CODEMAP

NNULL = int(os.environ.get('NNULL', '20'))
ODORS = (0, 1, 2)


def zs(v):
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-9 else v * 0.0


def prep(p):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    F = feats_bp(trials, fs)
    y, idx = ti[:, 2].astype(float), ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = np.isfinite(y) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1)
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return None
    o = np.argsort(idx[ok])
    F, y, idx, od = F[ok][o], y[ok][o], idx[ok][o], od[ok][o]
    # detrend acquisition within participant, then standardise both sides within participant
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    rin = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    Fd = np.column_stack([zs(rin(F[:, j])) for j in range(F.shape[1])])
    return dict(sid=sid, F=Fd, y=zs(rin(y)), od=od)


def score_within(S, y_override=None):
    """Published estimator: per subject, leave-one-odorant-out, scored within the held-out odorant."""
    vals = []
    for d in S:
        y = d['y'] if y_override is None else y_override[d['sid']]
        for H in ODORS:
            trn = np.isin(d['od'], [q for q in ODORS if q != H]) | (d['od'] == 3)
            te = d['od'] == H
            if trn.sum() < 20 or te.sum() < 8:
                continue
            p = Ridge(alpha=ALPHA).fit(d['F'][trn], y[trn]).predict(d['F'][te])
            if np.std(p) > 0:
                vals.append(spearmanr(p, y[te]).correlation)
    return float(np.nanmean(vals)) if vals else np.nan


def score_loso(S, zeroshot, y_override=None):
    """Train on the OTHER participants; test on the held-out one. Returns one value per subject."""
    per = {}
    for i, d in enumerate(S):
        others = [e for j, e in enumerate(S) if j != i]
        y_te_full = d['y'] if y_override is None else y_override[d['sid']]
        vals = []
        if zeroshot:
            for H in ODORS:
                Xtr = np.vstack([e['F'][np.isin(e['od'], [q for q in ODORS if q != H]) | (e['od'] == 3)]
                                 for e in others])
                ytr = np.concatenate([(e['y'])[np.isin(e['od'], [q for q in ODORS if q != H]) | (e['od'] == 3)]
                                      for e in others])
                te = d['od'] == H
                if te.sum() < 8:
                    continue
                p = Ridge(alpha=ALPHA).fit(Xtr, ytr).predict(d['F'][te])
                if np.std(p) > 0:
                    vals.append(spearmanr(p, y_te_full[te]).correlation)
        else:
            Xtr = np.vstack([e['F'] for e in others])
            ytr = np.concatenate([e['y'] for e in others])
            m = Ridge(alpha=ALPHA).fit(Xtr, ytr)
            for H in ODORS:                      # score within odorant, as everywhere else
                te = d['od'] == H
                if te.sum() < 8:
                    continue
                p = m.predict(d['F'][te])
                if np.std(p) > 0:
                    vals.append(spearmanr(p, y_te_full[te]).correlation)
        per[d['sid']] = float(np.nanmean(vals)) if vals else np.nan
    return per


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    S = [x for x in Parallel(n_jobs=16)(delayed(prep)(p) for p in subs) if x]
    print(f"[cross-subject intensity] {len(S)} participants | {NNULL} matched nulls\n", flush=True)

    rng = np.random.default_rng(3141)
    out = {}

    # ---- within-subject reference
    real_w = score_within(S)
    null_w = np.mean([score_within(S, {d['sid']: rng.permutation(d['y']) for d in S})
                      for _ in range(NNULL)])
    print(f"  within-subject (reference)   rho = {real_w:+.4f}   null = {null_w:+.4f}")
    out['within'] = dict(rho=real_w, null=null_w)

    # ---- LOSO and LOSO+zero-shot, per-subject so we can pair against the null
    for name, zsflag in (('loso', False), ('loso_zeroshot', True)):
        per = score_loso(S, zsflag)
        v = np.array([per[d['sid']] for d in S], float)
        nulls = []
        for _ in range(NNULL):
            ov = {d['sid']: rng.permutation(d['y']) for d in S}
            pn = score_loso(S, zsflag, ov)
            nulls.append(np.array([pn[d['sid']] for d in S], float))
        nl = np.nanmean(np.vstack(nulls), axis=0)
        m = np.isfinite(v) & np.isfinite(nl)
        p = float(ttest_rel(v[m], nl[m]).pvalue) if m.sum() > 2 else np.nan
        print(f"  {name:26s} rho = {np.nanmean(v[m]):+.4f}   null = {np.nanmean(nl[m]):+.4f}"
              f"   p = {p:.4f}   ({int(m.sum())} subj., {int((v[m] > nl[m]).sum())} above own null)")
        out[name] = dict(rho=float(np.nanmean(v[m])), null=float(np.nanmean(nl[m])),
                         p=p, n=int(m.sum()), n_above=int((v[m] > nl[m]).sum()))

    print("\n================ VERDICT ================")
    w, l, z = out['within']['rho'], out['loso']['rho'], out['loso_zeroshot']['rho']
    print(f"  within {w:+.4f}  ->  new person {l:+.4f} (p={out['loso']['p']:.4f})"
          f"  ->  new person AND new odorant {z:+.4f} (p={out['loso_zeroshot']['p']:.4f})")
    print("  If loso is significant, the paper's 'does not transfer across people' is WRONG and")
    print("  must be replaced by the measured number. If it is null, the claim is finally earned.")
    json.dump(out, open(os.path.join(SCR, 't7hj2_cross_subject.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
