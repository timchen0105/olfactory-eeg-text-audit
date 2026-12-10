"""
EegDot — text-target alignment x prototype averaging, with the position control that this dataset
STRUCTURALLY requires.
==================================================================================================
EegDot has the richest odor set in the project (13 odors, canonical text descriptions in ODOR_DESC)
but the worst design: it is BLOCKED, one block per odor, so WITHIN a subject acquisition time is
perfectly collinear with odor identity. Consequences that are not negotiable:
  * A within-subject decode is uninterpretable: a position-only decoder reaches 1.000, and removing
    time necessarily removes odor as well. We therefore do NOT report within-subject numbers.
  * The only interpretable analysis is CROSS-SUBJECT (leave-one-subject-out): the test subject's own
    time axis is never used to train, so a shared odor code — if any — is what transfers.
  * Even cross-subject, block ORDER is near-fixed across subjects, so residual position information
    survives. Prior work in this project showed a cross-subject cov+Riemannian "positive" (0.392,
    perm-p .002) that turned out to be residual acquisition POSITION once position was included as a
    continuous covariate. So position is partialled out here, and a position-matched contrast is run.

WHAT AVERAGING CAN DO HERE. Being blocked is bad for causal interpretation but good for prototype
quality: there are many trials per odor, so averaging can build clean per-odor prototypes. If a shared
text-alignable odor code exists but is noise-limited, cross-subject retrieval should improve with k.
That is exactly the single-arm "does this target have signal" question for which averaging is a
legitimate power boost.

TESTS, all cross-subject LOSO over the 13 ODOR_DESC descriptions, at k = 1, 2, 4, 8, all:
  retrieval  Hit@1 / Hit@3 / MRR against the 13 text centroids, vs a shuffled-description null
  text axes  pleasant-unpleasant and intense-faint projections of the predicted embedding
  POSITION   the same pipeline with odor replaced by mean acquisition position -> if position decodes
             and the text target does not, the dataset is measuring the clock, which is the documented
             failure mode
  RANDOM     13 random unit vectors in place of the descriptions -> acid control
"""
import os, sys, json, warnings, numpy as np, h5py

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
os.chdir(PROJECT_ROOT)
PARENT = os.path.dirname(SCRIPT_DIR)
SCR = os.path.join(PARENT, 'plan123_intensity_text')
sys.path.insert(0, PARENT); sys.path.insert(0, SCR)
from eegdot_retrieval_gate import ODOR_DESC, NODOR, bandpower_feats, H5
from scipy.stats import spearmanr, ttest_rel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed

ALPHA = 100.0
KS = [1, 2, 4, 8, 0]                       # 0 = all trials of that odor in that subject
NSHUF = 200
CACHE = os.path.join(SCR, 'eegdot_feats_cache.npz')
PLEAS_POS = ['a pleasant lovely delightful smell', 'a beautiful fragrant agreeable scent']
PLEAS_NEG = ['a foul unpleasant disgusting stench', 'a nasty repulsive revolting odor']
INT_POS = ['a strong intense overpowering smell', 'a powerful pungent concentrated odor']
INT_NEG = ['a faint weak barely noticeable smell', 'a light delicate subtle scent']


def load_all():
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        return d['X'], d['y'], d['subj'], d['pos']
    X, y, subj, pos = [], [], [], []
    with h5py.File(H5, 'r') as f:
        keys = sorted(f.keys())
        for i, k in enumerate(keys):
            g = f[k]
            X.append(bandpower_feats(np.asarray(g['eeg'])))
            y.append(int(g['label'][()])); subj.append(int(g['subject'][()])); pos.append(i)
    X = np.asarray(X, np.float64); y = np.asarray(y); subj = np.asarray(subj)
    pos = np.asarray(pos, float)
    # position must be WITHIN subject, so re-index per subject in file order
    for s in np.unique(subj):
        m = subj == s
        pos[m] = np.argsort(np.argsort(pos[m])).astype(float)
    np.savez(CACHE, X=X, y=y, subj=subj, pos=pos)
    return X, y, subj, pos


def prototypes(X, y, pos, k, rng):
    """Per-odor super-samples of k trials. k=0 -> one prototype per odor."""
    Xs, ys, ps = [], [], []
    for o in np.unique(y):
        idx = rng.permutation(np.where(y == o)[0])
        kk = len(idx) if k == 0 else k
        for i in range(max(1, len(idx) // kk)):
            sl = idx[i * kk:(i + 1) * kk]
            if len(sl):
                Xs.append(X[sl].mean(0)); ys.append(o); ps.append(pos[sl].mean())
    return np.stack(Xs), np.array(ys), np.array(ps, float)


def loso_cell(X, y, subj, pos, k, E, E_rand, axes, seed):
    """Cross-subject LOSO. Returns retrieval + axis + position metrics."""
    rng = np.random.default_rng(seed)
    res = {m: [] for m in ('hit1', 'hit3', 'mrr', 'shuf_hit1', 'rand_hit1',
                           'ax_pleasant', 'ax_intense', 'pos_rho')}
    for s in np.unique(subj):
        tr, te = subj != s, subj == s
        Xtr, ytr, ptr = prototypes(X[tr], y[tr], pos[tr], k, rng)
        Xte, yte, pte = prototypes(X[te], y[te], pos[te], k, rng)
        if len(ytr) < NODOR or len(yte) < 5:
            continue
        sc = StandardScaler().fit(Xtr)
        Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
        # --- text target
        P = Ridge(alpha=ALPHA).fit(Ztr, E[ytr]).predict(Zte)
        Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
        Cn = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
        sim = Pn @ Cn.T
        order = np.argsort(-sim, axis=1)
        rk = np.array([np.where(order[i] == yte[i])[0][0] for i in range(len(yte))])
        res['hit1'].append(float((rk == 0).mean())); res['hit3'].append(float((rk < 3).mean()))
        res['mrr'].append(float((1.0 / (rk + 1)).mean()))
        for an, ax in axes.items():
            res[f'ax_{an}'].append(spearmanr(P @ ax, (E[yte] @ ax)).correlation)
        # --- shuffled-description null
        hh = []
        for _ in range(NSHUF // 10):
            pe = rng.permutation(NODOR); Es = E[pe]
            P2 = Ridge(alpha=ALPHA).fit(Ztr, Es[ytr]).predict(Zte)
            P2n = P2 / (np.linalg.norm(P2, axis=1, keepdims=True) + 1e-12)
            E2n = Es / (np.linalg.norm(Es, axis=1, keepdims=True) + 1e-12)
            o2 = np.argsort(-(P2n @ E2n.T), axis=1)
            hh.append(float(np.mean([o2[i][0] == yte[i] for i in range(len(yte))])))
        res['shuf_hit1'].append(float(np.mean(hh)))
        # --- random-code acid
        Pr = Ridge(alpha=ALPHA).fit(Ztr, E_rand[ytr]).predict(Zte)
        Prn = Pr / (np.linalg.norm(Pr, axis=1, keepdims=True) + 1e-12)
        Ern = E_rand / (np.linalg.norm(E_rand, axis=1, keepdims=True) + 1e-12)
        orr = np.argsort(-(Prn @ Ern.T), axis=1)
        res['rand_hit1'].append(float(np.mean([orr[i][0] == yte[i] for i in range(len(yte))])))
        # --- POSITION target: does the clock transfer where the odor code does not?
        pp = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, ptr).predict(Zte)).ravel()
        res['pos_rho'].append(spearmanr(pp, pte).correlation)
    return {m: (float(np.nanmean(v)) if len(v) else np.nan) for m, v in res.items()}, res


def main():
    X, y, subj, pos = load_all()
    print(f"[EegDot multi-target x averaging] X{X.shape} | {len(np.unique(subj))} subjects | "
          f"{NODOR} odors | k = {['all' if k == 0 else k for k in KS]}")
    print(f"  ⚠ BLOCKED design: within-subject time == odor, so ONLY cross-subject LOSO is reported.\n",
          flush=True)
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E = enc.encode([ODOR_DESC[i][1] for i in range(NODOR)],
                   normalize_embeddings=True).astype(np.float64)
    rg = np.random.default_rng(11)
    E_rand = rg.standard_normal((NODOR, E.shape[1])); E_rand /= np.linalg.norm(E_rand, axis=1, keepdims=True)
    ax_of = lambda p, n: (lambda a: a / np.linalg.norm(a))(
        enc.encode(p, normalize_embeddings=True).mean(0) - enc.encode(n, normalize_embeddings=True).mean(0))
    axes = {'pleasant': ax_of(PLEAS_POS, PLEAS_NEG), 'intense': ax_of(INT_POS, INT_NEG)}

    out = {}
    print("=" * 112)
    print(f"  CROSS-SUBJECT LOSO text retrieval over {NODOR} descriptions   (chance Hit@1 = "
          f"{1/NODOR:.3f}, Hit@3 = {3/NODOR:.3f})")
    print("=" * 112)
    print(f"{'k':>6s}{'Hit@1':>9s}{'shuf':>8s}{'p':>8s}{'rand-code':>11s}{'Hit@3':>9s}{'MRR':>8s}"
          f"{'ax_pleasant':>13s}{'ax_intense':>12s}{'POSITION rho':>14s}")
    R = Parallel(n_jobs=min(8, len(KS)))(
        delayed(loso_cell)(X, y, subj, pos, k, E, E_rand, axes, 100 + i) for i, k in enumerate(KS))
    for k, (m, raw) in zip(KS, R):
        h, sh = np.array(raw['hit1']), np.array(raw['shuf_hit1'])
        p = ttest_rel(h, sh, nan_policy='omit').pvalue if len(h) == len(sh) and len(h) > 2 else np.nan
        print(f"{('all' if k == 0 else k):>6}{m['hit1']:>9.3f}{m['shuf_hit1']:>8.3f}{p:>8.4f}"
              f"{m['rand_hit1']:>11.3f}{m['hit3']:>9.3f}{m['mrr']:>8.3f}"
              f"{m['ax_pleasant']:>+13.3f}{m['ax_intense']:>+12.3f}{m['pos_rho']:>+14.3f}")
        out[f'k{k}'] = dict(m, p_vs_shuf=float(p) if np.isfinite(p) else None)
    json.dump(dict(n_subjects=int(len(np.unique(subj))), n_odors=NODOR, ks=KS, results=out),
              open(os.path.join(SCR, 'eegdot_multitarget_averaging.json'), 'w'), indent=2)
    print(f"\n[saved] eegdot_multitarget_averaging.json")
    print("[read] Text alignment counts only if Hit@1 beats its SHUFFLED-DESCRIPTION null (not merely "
          "1/13) and rises with k. Read the POSITION column alongside it: if position transfers "
          "cross-subject while the text target does not, EegDot is measuring the near-fixed block ORDER, "
          "which is this dataset's documented failure mode — and a text 'positive' obtained at the same "
          "time would be that clock in disguise. The random-code column must stay at the shuffled level.")


if __name__ == '__main__':
    main()
