"""
Does the ladder's SEMANTIC ORDER matter, or only the rung<->target bijection?
============================================================================
WHY THIS SCRIPT EXISTS.  `t7hj2_intensity_text.py` already reports a "shuffle-text ladder"
control (`shuftext_rho` = +0.002 / -0.004 / -0.000), which looks like decisive evidence that the
ordering of the seven phrases matters.  **That number is vacuous.**  The code is

    perm = rng.permutation(NRUNG); Es = E_text[perm]   # rung b is trained toward Es[b]
    Ps   = cv_predict(Es[b], split_idx)
    lvls = retrieve_levels(Ps, Es)                     # retrieval is over the SAME Es -> lvls ~= b
    shuftext_rho = spearmanr(inv[lvls], r)             # <-- inv = argsort(perm)

Training and retrieval both use the same permuted ladder, so a correct prediction already returns
the true rung `b`.  Applying `inv[]` afterwards re-scrambles an answer that was already right, so
the statistic is ~0 for ANY model, however good.  It measures "does permuting the output labels
destroy the correlation" -- which needs no experiment.

THE FIX is one character of intent: score the retrieved rung index directly,

    spearmanr(lvls, r)

which asks the question we actually care about: if rung b is trained toward the phrase that
*belongs to some other rung*, can the model still recover b?  If yes, the ladder's semantic
ordering is irrelevant and only the bijection rung->target does any work.

FOUR CONDITIONS, all with identical features, splits, alpha and scoring:
  text        rung b -> E_text[b]                 order + semantics intact
  scrambled   rung b -> E_text[perm[b]]           bijection intact, SEMANTIC ORDER DESTROYED
  random      rung b -> E_rand[b]                 bijection intact, SEMANTICS DESTROYED entirely
  null        ratings permuted across trials      BIJECTION DESTROYED, semantics intact
Plus `scrambled_old`, the buggy inv[] statistic, reported side by side so the difference between
"vacuous by construction" and "a real test" is visible rather than asserted.

20 independent ladder permutations and 20 random ladders (the original used a single seed, i.e. a
sample of one).  Read: if `scrambled` ~= `text` while `null` ~= 0, the honest claim is alignment to
an ORDINAL SCALE that language merely labels.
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

NPERM = 20          # ladder permutations / random ladders -- not a sample of one
REGIMES = ['cv', 'timeblock', 'detrend']


def cv_predict(F, target, split_idx, n):
    pred = np.zeros((n, target.shape[1]))
    for tr, te in split_idx:
        sc = StandardScaler().fit(F[tr])
        m = Ridge(alpha=ALPHA).fit(sc.transform(F[tr]), target[tr])
        pred[te] = m.predict(sc.transform(F[te]))
    return pred


def run_subject(sid, F, r, idx, E_text, regime):
    rng = np.random.default_rng(4242 + sid)
    if regime == 'detrend':
        F = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
        r = _resid(r, idx)
    n = len(r)
    if regime == 'timeblock':
        cut = int(n * 0.7)
        split_idx = [(np.arange(cut), np.arange(cut, n))]
    else:
        split_idx = list(KFold(5, shuffle=True, random_state=0).split(F))
    b = quantize(r)
    o = {}

    # -- text: the real ladder
    P = cv_predict(F, E_text[b], split_idx, n)
    o['text'] = spearmanr(retrieve_levels(P, E_text), r).correlation

    # -- scrambled: same seven sentences, assigned to the WRONG rungs
    fixed, buggy = [], []
    for i in range(NPERM):
        perm = np.random.default_rng(7000 + i).permutation(NRUNG)
        Es = E_text[perm]
        lv = retrieve_levels(cv_predict(F, Es[b], split_idx, n), Es)
        fixed.append(spearmanr(lv, r).correlation)                    # the honest statistic
        buggy.append(spearmanr(np.argsort(perm)[lv], r).correlation)  # the vacuous original
    o['scrambled'] = float(np.nanmean(fixed))
    o['scrambled_old'] = float(np.nanmean(buggy))

    # -- random: no semantics at all
    rr = []
    for i in range(NPERM):
        Er = np.random.default_rng(9000 + i).standard_normal((NRUNG, 384))
        Er /= np.linalg.norm(Er, axis=1, keepdims=True)
        rr.append(spearmanr(retrieve_levels(cv_predict(F, Er[b], split_idx, n), Er), r).correlation)
    o['random'] = float(np.nanmean(rr))

    # -- null: destroy the rung<->trial bijection, keep the real ladder
    rp = rng.permutation(r)
    lvn = retrieve_levels(cv_predict(F, E_text[quantize(rp)], split_idx, n), E_text)
    o['null'] = spearmanr(lvn, rp).correlation
    return sid, o


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    E_text = SentenceTransformer('all-MiniLM-L6-v2', device='cpu').encode(
        LADDER, normalize_embeddings=True).astype(np.float64)
    adj = np.mean([E_text[i] @ E_text[i + 1] for i in range(NRUNG - 1)])
    print(f"[scrambled-ladder, FIXED scoring] {len(subs)} subject files | {NPERM} permutations")
    print(f"  text ladder adjacent-cos = {adj:+.3f} (smoothly ordered)\n", flush=True)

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

    out = {}
    for reg in REGIMES:
        res = dict(Parallel(n_jobs=16)(delayed(run_subject)(sid, F, r, i, E_text, reg)
                                       for sid, (F, r, i) in DATA.items()))
        col = lambda k: np.array([v[k] for v in res.values()], float)
        null = col('null')
        print(f"============ regime = {reg} ============")
        print(f"{'condition':16s}{'mean rho':>10s}{'>0':>5s}{'vs null p':>11s}{'vs text p':>11s}")
        for k in ['text', 'scrambled', 'random', 'scrambled_old', 'null']:
            v = col(k)
            pn = '--' if k == 'null' else f"{ttest_rel(v, null).pvalue:.4f}"
            pt = '--' if k == 'text' else f"{ttest_rel(v, col('text')).pvalue:.4f}"
            print(f"{k:16s}{np.nanmean(v):>+10.4f}{int((v > 0).sum()):>5d}{pn:>11s}{pt:>11s}")
        out[reg] = {k: col(k).tolist() for k in ['text', 'scrambled', 'random',
                                                 'scrambled_old', 'null']}
        t, s = col('text'), col('scrambled')
        print(f"  -> scrambled recovers {100 * np.nanmean(s) / max(np.nanmean(t), 1e-9):.0f}% "
              f"of the text ladder's rho; null is at {np.nanmean(null):+.4f}\n", flush=True)

    json.dump(out, open(os.path.join(SCR, 't7hj2_scrambled_ladder_fixed.json'), 'w'), indent=1)
    print("[read] scrambled ~= text  => the ladder's SEMANTIC ORDER is irrelevant; only the")
    print("       rung<->target bijection does work. Combined with null ~= 0, the honest claim is")
    print("       alignment to an ORDINAL SCALE that language merely labels.")
    print("       scrambled_old is the vacuous inv[] statistic, shown for contrast only.")


if __name__ == '__main__':
    main()
