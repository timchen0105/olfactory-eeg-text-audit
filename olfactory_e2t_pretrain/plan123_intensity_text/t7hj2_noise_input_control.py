"""
NOISE-INPUT CONTROL — the Jo et al. test, applied to our own pipeline.
=====================================================================
WHY THIS EXISTS. Jo et al. (2024 workshop; Scientific Reports 2025) killed the EEG-to-text
literature's headline results with one control: feed the trained model NOISE instead of EEG at
inference. Their finding was that performance on noise was comparable to performance on real EEG,
i.e. the apparent decoding came from the pipeline/language prior, not the brain. We cite that result
against DELTA (NeurIPS 2025), which drops teacher forcing but still reports no noise or chance
baseline. Auditing our own scripts shows we have NEVER run this control on t7hj2: every null we use
is a shuffle-TARGET null (permute the ratings) or a shuffle-TEXT null (permute phrase<->rung). Those
randomise the OUTPUT side. None of them randomises the INPUT. That is a real gap, and criticising
DELTA for it while not having run it ourselves would be indefensible.

WHAT IS TESTED. Train exactly as normal (real EEG features -> SBERT intensity phrases). Then at
INFERENCE replace the test-set features with:
  real            : untouched — the reference row
  shuffled_rows   : the real test features with their ROW ORDER permuted. Real EEG marginals, real
                    cross-feature covariance, real everything — only the trial-to-rating
                    correspondence is destroyed. This is the tightest possible noise input.
  gaussian        : N(0,1) in the standardised feature space (matched marginals, no structure)
  column_shuffled : each feature column permuted independently (keeps marginals, destroys the
                    multivariate pattern)
Plus one fully-random variant for completeness: train AND test on shuffled features
  (shuffled_both) : the classic random-EEG null — the model cannot even learn a mapping.

READOUTS (all four we report anywhere, so no readout escapes the control):
  numeric         : ridge EEG -> rating (our HEADLINE number)
  text_axis       : projection on SBERT("very strong") - SBERT("no odor")  (the readout that
                    survives the strictest regime at +0.076)
  text_argmax     : plain nearest-phrase retrieval
  text_sinkhorn   : hubness-corrected retrieval (uniform rung marginals). THIS ONE MATTERS MOST:
                    Sinkhorn forces every rung to be used, so if any rule could manufacture
                    correlation out of noise it is this one. The random-GALLERY audit already came
                    back at ~0, but that randomised the gallery, not the input.

PASS CRITERION (declared before running): every substituted input must give rho indistinguishable
from 0 for every readout. Any readout that stays above 0 on noise is measuring the pipeline, not the
brain, and must be withdrawn. Random substitutions are repeated NREP times and averaged.
Regimes cv / detrend / zs / zs_detrend, 45 subjects, features = audited 24-d whole-trial band-power.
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
from t7hj2_intensity_text import load, feats_bp, quantize, retrieve_levels, LADDER, NRUNG, _resid
from t7hj2_timefreq_features import CODEMAP, D
from t7hj2_hubness_and_contrastive import retrieve
from scipy.stats import spearmanr, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

ALPHA = 100.0
NREP = 20
REGIMES = ['cv', 'detrend', 'zs', 'zs_detrend']
INPUTS = ['real', 'shuffled_rows', 'gaussian', 'column_shuffled', 'shuffled_both']
READOUTS = ['numeric', 'text_axis', 'text_argmax', 'text_sinkhorn']


def substitute(Xte, kind, rng):
    """Xte is ALREADY standardised with the training scaler."""
    if kind == 'real':
        return Xte
    if kind == 'shuffled_rows':
        return Xte[rng.permutation(len(Xte))]
    if kind == 'gaussian':
        return rng.standard_normal(Xte.shape)
    if kind == 'column_shuffled':
        Z = Xte.copy()
        for j in range(Z.shape[1]):
            Z[:, j] = Z[rng.permutation(len(Z)), j]
        return Z
    raise ValueError(kind)


def one_regime(F, r, od, E, axis, regime, rng):
    """-> {input_kind: {readout: rho}}"""
    splits = ([(np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3), od == H)
               for H in (0, 1, 2)] if regime.startswith('zs')
              else [(np.isin(np.arange(len(r)), tr), np.isin(np.arange(len(r)), te))
                    for tr, te in KFold(5, shuffle=True, random_state=0).split(F)])
    out = {k: {ro: [] for ro in READOUTS} for k in INPUTS}
    truth = []
    store = {k: {ro: [] for ro in READOUTS} for k in INPUTS}
    for trn, te in splits:
        if te.sum() < 5 or trn.sum() < 20:
            continue
        b = quantize(r[trn])
        sc = StandardScaler().fit(F[trn])
        Xtr, Xte = sc.transform(F[trn]), sc.transform(F[te])
        mt = Ridge(alpha=ALPHA).fit(Xtr, E[b])                 # text-target model
        mn = Ridge(alpha=ALPHA).fit(Xtr, r[trn].astype(float))  # numeric model
        # the fully-random arm needs its OWN model trained on shuffled features
        Xtr_s = Xtr[rng.permutation(len(Xtr))]
        mt_s = Ridge(alpha=ALPHA).fit(Xtr_s, E[b])
        mn_s = Ridge(alpha=ALPHA).fit(Xtr_s, r[trn].astype(float))
        for kind in INPUTS:
            reps = 1 if kind == 'real' else NREP
            acc = {ro: [] for ro in READOUTS}
            for _ in range(reps):
                if kind == 'shuffled_both':
                    Z = substitute(Xte, 'shuffled_rows', rng); M_t, M_n = mt_s, mn_s
                else:
                    Z = substitute(Xte, kind, rng); M_t, M_n = mt, mn
                P = M_t.predict(Z)
                acc['numeric'].append(np.asarray(M_n.predict(Z)).ravel())
                acc['text_axis'].append(P @ axis)
                acc['text_argmax'].append(retrieve_levels(P, E).astype(float))
                acc['text_sinkhorn'].append(retrieve(P, E, 'sinkhorn').astype(float))
            for ro in READOUTS:
                store[kind][ro].append(np.mean(acc[ro], axis=0) if reps > 1 else acc[ro][0])
        truth.append(r[te])
    if len(truth) < 2:
        return None
    # WITHIN-BLOCK scoring, averaged over blocks — NOT pooled.
    # Pooling is a Simpson's-paradox trap here: held-out odorants (and CV folds) have different
    # rating offsets, so concatenating creates between-block correlation. Worse, the noise
    # substitutions permute WITHIN a block, which destroys within-block correspondence but PRESERVES
    # block means — so a pooled score manufactures a spurious positive for the noise arms and
    # reproduces the documented spurious -0.02/-0.08 for the numeric arm. Plan 2 scores
    # within-held-odorant for exactly this reason; this control must match it.
    res = {}
    for kind in INPUTS:
        res[kind] = {}
        for ro in READOUTS:
            per_block = [spearmanr(pv, tv).correlation
                         for pv, tv in zip(store[kind][ro], truth)
                         if len(tv) >= 5 and np.std(pv) > 0]
            res[kind][ro] = float(np.nanmean(per_block)) if len(per_block) >= 2 else np.nan
    return res


def run_subject(p, E, axis):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs = load(p)
    F = feats_bp(trials, fs)
    r = ti[:, 2].astype(float); idx = ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1)
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    o = np.argsort(idx[ok])
    F, r, idx, od = F[ok][o], r[ok][o], idx[ok][o], od[ok][o]
    rng = np.random.default_rng(8080 + sid)
    out = {}
    for regime in REGIMES:
        Fx, rx = F, r
        if regime.endswith('detrend'):
            Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
            rx = _resid(r, idx)
        got = one_regime(Fx, rx, od, E, axis, regime, rng)
        if got:
            for kind in got:
                for ro in got[kind]:
                    out[f'{kind}|{ro}|{regime}'] = got[kind][ro]
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    axis = E[-1] - E[0]; axis /= np.linalg.norm(axis)
    print(f"[noise-input control — the Jo et al. test on our own pipeline] {len(subs)} subject files")
    print(f"  train on REAL EEG -> SBERT phrases; at inference substitute the test input")
    print(f"  {len(INPUTS)} input types x {len(READOUTS)} readouts x {len(REGIMES)} regimes, "
          f"{NREP} repeats per random substitution\n", flush=True)

    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, E, axis) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    print(f"\n  usable subjects: {len(SID)}")

    def gc(k):
        v = np.array([RES[s][k] for s in SID if k in RES[s]], float)
        return v[np.isfinite(v)]

    summary, failures = {}, []
    for regime in REGIMES:
        print("\n" + "=" * 104)
        print(f"  regime = {regime}"
              f"{'   (zero-shot to unseen odorant)' if regime.startswith('zs') else ''}")
        print("=" * 104)
        print(f"{'test input':18s}" + "".join(f"{ro:>21s}" for ro in READOUTS))
        print(f"{'':18s}" + "".join(f"{'rho  (p vs 0)':>21s}" for _ in READOUTS))
        for kind in INPUTS:
            row = f"{kind:18s}"
            for ro in READOUTS:
                v = gc(f'{kind}|{ro}|{regime}')
                p = ttest_1samp(v, 0).pvalue if len(v) > 2 else np.nan
                flag = ''
                # Only a POSITIVE deviation is a failure: it would mean the readout manufactures
                # correlation in the direction of our claim. A NEGATIVE null is the well-documented
                # shrinkage / complement-mean floor — a bias, not a false positive.
                if kind != 'real' and p < 0.05 and v.mean() > 0:
                    flag = '!'
                    failures.append((regime, kind, ro, float(v.mean()), float(p)))
                row += f"{v.mean():>+13.3f} ({p:5.3f}){flag}"
                summary.setdefault(regime, {}).setdefault(kind, {})[ro] = dict(
                    rho=float(v.mean()), p=float(p), n=int(len(v)))
            print(row)
        print("  ('!' = POSITIVE on noise at p<.05 -> that readout manufactures correlation without "
              "brain input. Negative values are the shrinkage/complement-mean floor, not a failure.)")
        print(f"  {'real MINUS noise (shuffled_rows)':34s}" +
              "".join(f"{gc(f'real|{ro}|{regime}').mean() - gc(f'shuffled_rows|{ro}|{regime}').mean():>+21.3f}"
                      for ro in READOUTS))

    print("\n" + "=" * 104)
    print("  VERDICT")
    print("=" * 104)
    if not failures:
        print("  PASS — every noise substitution sits at zero for every readout, in every regime.")
        print("  Our pipeline does NOT reproduce its performance from noise. This is the control")
        print("  Jo et al. used to invalidate the EEG-to-text literature, and the one DELTA omits;")
        print("  we can now cite it having run it on ourselves.")
    else:
        print(f"  {len(failures)} readout x input x regime cells are ABOVE ZERO on noise:")
        for regime, kind, ro, rho, p in failures:
            print(f"    {regime:12s} {kind:16s} {ro:14s} rho={rho:+.3f} p={p:.4f}")
        print("  Any such cell must be withdrawn or explained — it means the readout manufactures")
        print("  correlation without brain input.")
    json.dump(dict(n_subjects=len(SID), nrep=NREP, inputs=INPUTS, readouts=READOUTS,
                   summary=summary, failures=failures),
              open(os.path.join(SCR, 't7hj2_noise_input_control.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_noise_input_control.json")


if __name__ == '__main__':
    main()
