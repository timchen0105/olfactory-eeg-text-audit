"""
PLAN 3: cast t7hj2's AUDITED per-trial perceived-intensity signal as an EEG -> intensity-TEXT
alignment/retrieval -- the clean, graded, confound-free replacement for Kato's Cyc-outlier effect.
==============================================================================================
t7hj2 (interleaved, confound gate PASSED; per-trial intensity readable = trialinfo col2). The
audited within-subject numeric result was Spearman(EEG-predicted, rated intensity) +0.079 (34/45).
HERE we ask the user's question directly: can EEG RETRIEVE the correct natural-language intensity
description above chance? A 7-rung ordinal ladder from "no odor" to "overpowering". Per subject,
quantize ratings into 7 rungs, train multi-output ridge EEG(band-power)->SBERT(rung phrase),
retrieve the nearest rung by cosine, and test whether the retrieved rung tracks the true rating.

ACID BATTERY (each 'positive' must clear it):
  * shuffle-target null  : permute the ratings -> retrieval must break (the honest null).
  * numeric target       : ridge EEG->rating directly (the audited +0.079) -- sanity the text path
                           doesn't lose the signal.
  * random-ordinal ladder: replace the 7 phrase embeddings with 7 random vectors (same rung
                           assignment). If text ~ random, the alignment is to the ordinal SCALAR and
                           the language semantics add nothing beyond ordinality (honest caveat, not a
                           disqualifier -- retrieval of the right phrase still works). If text BEATS
                           random on ordinal error, the smooth text geometry genuinely helps.
  * shuffle-text ladder  : permute which phrase sits at which rung -> destroys the ordering.
  * time-blocked split   : train first 70% by acquisition index, test last 30% (drift control).
Features = log band-power (6 bands x 4 OB/PC ROI ch = 24), the audited winner (ERP contributes 0).
Air trials INCLUDED (detection is at chance here, so no odor-vs-air shortcut; air anchors rung 0).
CPU-parallel over subjects; OMP_NUM_THREADS=1.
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
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
from scipy.io import loadmat
from scipy.signal import welch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

D = os.path.join(PROJECT_ROOT, 'raw_data/external_olfactory/lundstrom_t7hj2')
SCR = SCRIPT_DIR
BANDS = [(1,4),(4,8),(8,13),(13,30),(30,50),(50,90)]
AIR = 64
ALPHA = 100.0
NRUNG = 7
LADDER = [
    "no odor at all, nothing detectable",
    "a very faint, barely noticeable smell",
    "a faint, weak smell",
    "a mild, moderate smell",
    "a clearly noticeable smell",
    "a strong smell",
    "a very strong, intense, overpowering smell",
]


def load(p):
    m = loadmat(p, squeeze_me=True, struct_as_record=False)['source_data_ROI']
    ti = np.asarray(m.trialinfo, dtype=float)
    tr = [np.asarray(t, dtype=np.float64) for t in np.asarray(m.trial).ravel()]
    tr = [t if t.shape[0] <= 8 else t.T for t in tr]
    tvec = np.asarray(np.asarray(m.time).ravel()[0], dtype=float)
    fs = float(round(1.0 / np.median(np.diff(tvec))))
    return tr, ti, fs


def feats_bp(trials, fs):
    out = []
    for x in trials:
        f, p = welch(x, fs=fs, nperseg=min(256, x.shape[1]), axis=1)
        bp = np.log(np.concatenate([p[:, (f >= lo) & (f < hi)].mean(1) for lo, hi in BANDS]) + 1e-24)
        out.append(bp)
    return np.stack(out)


def quantize(r, nb=NRUNG):
    """rank -> nb balanced ordinal bins 0..nb-1."""
    order = np.argsort(np.argsort(r))
    return np.floor(order / len(r) * nb).astype(int).clip(0, nb - 1)


def retrieve_levels(P, E):
    """nearest rung by cosine; P (n,d) predicted, E (nrung,d) ladder -> predicted rung per trial."""
    Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    return (Pn @ En.T).argmax(1)


def _resid(v, t):
    """remove linear+quadratic acquisition-index trend from v (matches t7hj2_rating_audit)."""
    Z = np.vstack([np.ones_like(t), t, t**2]).T
    return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]


def run_subject(sid, F, r, idx, E_text, E_rand, axis_text, splits='cv', seed=0):
    """F,r,idx are CHRONOLOGICAL (sorted by acquisition index). splits in {cv,timeblock,detrend}."""
    rng = np.random.default_rng(seed + sid)
    if splits == 'detrend':                          # strict drift control: detrend BOTH sides
        F = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
        r = _resid(r, idx)
    n = len(r)
    b = quantize(r)                                  # ordinal rung per trial
    out = {}
    def cv_predict(target_matrix_or_vec, split_idx):
        pred = np.zeros((n, target_matrix_or_vec.shape[1]) if target_matrix_or_vec.ndim == 2 else n)
        for tr, te in split_idx:
            sc = StandardScaler().fit(F[tr])
            Xtr, Xte = sc.transform(F[tr]), sc.transform(F[te])
            m = Ridge(alpha=ALPHA).fit(Xtr, target_matrix_or_vec[tr])
            pred[te] = m.predict(Xte)
        return pred
    if splits == 'timeblock':                        # chronological holdout: train first 70%, test last 30%
        cut = int(n * 0.7); split_idx = [(np.arange(cut), np.arange(cut, n))]
    else:                                            # cv / detrend both use shuffled 5-fold
        split_idx = list(KFold(5, shuffle=True, random_state=0).split(F))
    # TEXT ladder
    P = cv_predict(E_text[b], split_idx); lvl = retrieve_levels(P, E_text)
    out['text_rho'] = spearmanr(lvl, r).correlation
    out['text_axis_rho'] = spearmanr(P @ axis_text, r).correlation
    out['text_mae'] = float(np.abs(lvl - b).mean())
    # RANDOM-ordinal ladder
    Pr = cv_predict(E_rand[b], split_idx); lvlr = retrieve_levels(Pr, E_rand)
    out['rand_rho'] = spearmanr(lvlr, r).correlation
    out['rand_mae'] = float(np.abs(lvlr - b).mean())
    # SHUFFLE-TEXT ladder (permute phrase<->rung)
    perm = rng.permutation(NRUNG); Es = E_text[perm]
    Ps = cv_predict(Es[b], split_idx); lvls = retrieve_levels(Ps, Es)
    # map retrieved position back through perm to a rung level for a fair ordinal corr
    inv = np.argsort(perm); out['shuftext_rho'] = spearmanr(inv[lvls], r).correlation
    # NUMERIC target (audited baseline)
    predn = np.zeros(n)
    for tr, te in split_idx:
        sc = StandardScaler().fit(F[tr]); m = Ridge(alpha=ALPHA).fit(sc.transform(F[tr]), r[tr])
        predn[te] = m.predict(sc.transform(F[te]))
    out['numeric_rho'] = spearmanr(predn, r).correlation
    # SHUFFLE-TARGET null (permute ratings, text ladder)
    rp = rng.permutation(r); bp = quantize(rp)
    Pnull = cv_predict(E_text[bp], split_idx); lvln = retrieve_levels(Pnull, E_text)
    out['null_rho'] = spearmanr(lvln, rp).correlation
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[t7hj2 plan3] {len(subs)} subjects | intensity-TEXT retrieval", flush=True)
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_text = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)     # (7,384)
    axis_text = E_text[-1] - E_text[0]; axis_text /= np.linalg.norm(axis_text)
    rng0 = np.random.default_rng(1)
    E_rand = rng0.standard_normal((NRUNG, 384)); E_rand /= np.linalg.norm(E_rand, axis=1, keepdims=True)
    # sanity: ladder embeddings should be smoothly ordered (adjacent more similar than distant)
    S = E_text @ E_text.T
    print(f"  ladder adjacency: mean adj-cos={np.mean([S[i,i+1] for i in range(6)]):.3f} "
          f"vs end-to-end cos={S[0,6]:.3f} (adj>end => smooth ordinal geometry)")

    DATA = {}
    def prep(p):
        sid = int(os.path.basename(os.path.dirname(p)))
        tr, ti, fs = load(p); F = feats_bp(tr, fs)
        r = ti[:, 2].astype(float); idx = ti[:, 1].astype(float)
        ok = np.isfinite(r) & np.isfinite(idx) & np.isfinite(F).all(1)
        F, r, idx = F[ok], r[ok], idx[ok]
        o = np.argsort(idx)                                  # CHRONOLOGICAL (fix: sort by acquisition index)
        return sid, F[o], r[o], idx[o]
    R = Parallel(n_jobs=min(16, len(subs)))(delayed(prep)(p) for p in subs)
    for sid, F, r, idx in R:
        if len(r) >= 40: DATA[sid] = (F, r, idx)
    print(f"  usable subjects: {len(DATA)} | feature dim {next(iter(DATA.values()))[0].shape[1]}", flush=True)

    for split_name in ['cv', 'timeblock', 'detrend']:
        res = Parallel(n_jobs=min(16, len(DATA)))(
            delayed(run_subject)(sid, F, r, idx, E_text, E_rand, axis_text, splits=split_name)
            for sid, (F, r, idx) in DATA.items())
        res = {sid: o for sid, o in res}
        def col(k): return np.array([o[k] for o in res.values()], float)
        keys = ['text_rho','text_axis_rho','rand_rho','shuftext_rho','numeric_rho','null_rho']
        print(f"\n============ split = {split_name} ============", flush=True)
        from scipy.stats import ttest_rel, ttest_1samp
        nsub = len(res)
        null = col('null_rho')
        print(f"{'target':16s}{'meanRho':>9s}{'>0':>6s}{'vsNull p':>10s}{'vs0 p':>9s}   (n={nsub})", flush=True)
        for k in keys:
            v = col(k)
            pv = ttest_rel(v, null).pvalue if k != 'null_rho' else np.nan
            p0 = ttest_1samp(v, 0).pvalue
            print(f"{k:16s}{v.mean():>+9.3f}{int((v>0).sum()):>6d}{pv:>10.4f}{p0:>9.4f}", flush=True)
        print(f"  ordinal MAE (rungs): text={col('text_mae').mean():.3f}  rand={col('rand_mae').mean():.3f}"
              f"  (lower=better; text<rand => smooth text geometry helps retrieval)", flush=True)
        json.dump({k: col(k).tolist() for k in keys + ['text_mae','rand_mae']},
                  open(os.path.join(SCR, f't7hj2_intensity_text_{split_name}.json'), 'w'), indent=2)
    print("\n[read] POSITIVE = text_rho > shuffle-target null (vsNull p<.05) AND numeric confirms signal. "
          "If text~=rand, alignment is to the ordinal intensity SCALAR (retrieval of the right phrase "
          "works, but language semantics beyond ordinality add nothing). Honest weak EEG->text positive.")


if __name__ == '__main__':
    main()
