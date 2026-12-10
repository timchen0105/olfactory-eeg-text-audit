"""
Close the last two unverified numbers in the AAAI paper.
=======================================================
(A) THE SIMPSON'S-PARADOX NUMBERS. The paper says pooling predictions across held-out odorants
    before correlating "gives spurious negatives (-0.021, -0.057) that vanish under within-block
    scoring". No artifact in the repo produces those two values -- the only -0.021/-0.057 in any log
    belong to fqw2m's familiarity separability matrix, which is a different quantity. So compute the
    pooled variant directly, with everything else held identical to Table 2.

    within-block : Spearman inside each held-out odorant, then average  (what the paper reports)
    pooled       : concatenate the three held-out blocks, then ONE Spearman

(B) THE POWER CLAIM. The paper says "roughly 85 participants would be needed to detect a language
    contribution of the size we can currently exclude". `t7hj2_random_axis_control.py` stores only
    group aggregates, so the per-participant gaps that claim needs were never saved. Recompute them:
    per participant, text-ladder axis rho minus the mean over NRAND random seven-point codes, under
    the headline regime. Then

        delta_excluded = mean_gap + 1.96 * SE(gap)       <- the largest gap our data still allows
        n_needed       = ((z_.975 + z_.80) / (delta_excluded / sd_gap))^2

    i.e. the n at which a true gap that size would be detected 80% of the time at alpha=.05.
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
from scipy.stats import spearmanr, norm
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp, quantize, ALPHA, NRUNG, LADDER
from t7hj2_timefreq_features import load_tv, CODEMAP

NRAND = int(os.environ.get('NRAND', '20'))
MIN_TEST = 8


def _resid(v, t):
    Z = np.vstack([np.ones_like(t), t, t ** 2]).T
    return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]


def scoring_variants(F, y, od, idx, detrend):
    """Return (within_block_rho, pooled_rho) -- identical model, two scoring rules."""
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    per_block, pool_p, pool_y = [], [], []
    for H in (0, 1, 2):
        trn = np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3)
        te = od == H
        if trn.sum() < 20 or te.sum() < MIN_TEST:
            continue
        if detrend:
            rin = lambda v: v - Z @ np.linalg.lstsq(Z[trn], v[trn], rcond=None)[0]
            Fx = np.column_stack([rin(F[:, j]) for j in range(F.shape[1])])
            yy = rin(y)
        else:
            Fx, yy = F, y
        sc = StandardScaler().fit(Fx[trn])
        p = np.asarray(Ridge(alpha=ALPHA).fit(sc.transform(Fx[trn]), yy[trn])
                       .predict(sc.transform(Fx[te]))).ravel()
        per_block.append(spearmanr(p, yy[te]).correlation)
        pool_p.append(p); pool_y.append(yy[te])
    if len(per_block) < 2:
        return np.nan, np.nan
    return (float(np.nanmean(per_block)),
            float(spearmanr(np.concatenate(pool_p), np.concatenate(pool_y)).correlation))


def axis_rho(F, r, od, E, axis):
    """zs_detrend axis-projection rho for one seven-point code."""
    vals = []
    for H in (0, 1, 2):
        te = od == H
        tr = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)
        if te.sum() < MIN_TEST or tr.sum() < 20:
            continue
        b = quantize(r[tr])
        sc = StandardScaler().fit(F[tr])
        P = Ridge(alpha=ALPHA).fit(sc.transform(F[tr]), E[b]).predict(sc.transform(F[te]))
        vals.append(spearmanr(P @ axis, r[te]).correlation)
    return float(np.nanmean(vals)) if len(vals) >= 2 else np.nan


def run_subject(p, E_text, ax_text, RAND):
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

    out = {}
    for reg, dt in (('zs', False), ('zs_detrend', True)):
        w, pl = scoring_variants(F, y, od, idx, dt)
        out[f'within|{reg}'], out[f'pooled|{reg}'] = w, pl

    Fd = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
    yd = _resid(y, idx)
    t = axis_rho(Fd, yd, od, E_text, ax_text)
    rs = [axis_rho(Fd, yd, od, E, a) for E, a in RAND]
    out['text_axis'] = t
    out['rand_axis'] = float(np.nanmean(rs))
    out['gap'] = t - float(np.nanmean(rs))
    return out


def main():
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_text = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    ax_text = np.linalg.svd(E_text - E_text.mean(0), full_matrices=False)[2][0]
    rng = np.random.default_rng(4242)
    RAND = []
    for _ in range(NRAND):
        E = rng.standard_normal((NRUNG, E_text.shape[1]))
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        RAND.append((E, np.linalg.svd(E - E.mean(0), full_matrices=False)[2][0]))

    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[close two gaps] {len(subs)} participants | {NRAND} random codes\n", flush=True)
    R = [r for r in Parallel(n_jobs=16)(
        delayed(run_subject)(p, E_text, ax_text, RAND) for p in subs) if r]
    print(f"  usable: {len(R)}\n")

    print("(A) SCORING RULE -- identical model, two ways of correlating")
    print(f"{'regime':>12s}{'within-block':>15s}{'pooled':>10s}")
    A = {}
    for reg in ('zs', 'zs_detrend'):
        w = np.nanmean([r[f'within|{reg}'] for r in R])
        p = np.nanmean([r[f'pooled|{reg}'] for r in R])
        A[reg] = dict(within=float(w), pooled=float(p))
        print(f"{reg:>12s}{w:>+15.4f}{p:>+10.4f}")
    print("  the paper prints -0.021 and -0.057 as the pooled values\n")

    g = np.array([r['gap'] for r in R], float)
    g = g[np.isfinite(g)]
    n, m, sd = len(g), g.mean(), g.std(ddof=1)
    se = sd / np.sqrt(n)
    hi = m + 1.96 * se
    z = norm.ppf(.975) + norm.ppf(.80)
    need = (z / (hi / sd)) ** 2 if hi > 0 else float('inf')
    print("(B) POWER FOR THE TEXT-MINUS-RANDOM GAP  (zs_detrend, axis read-out)")
    print(f"     text  {np.nanmean([r['text_axis'] for r in R]):+.4f}   "
          f"random {np.nanmean([r['rand_axis'] for r in R]):+.4f}")
    print(f"     gap   {m:+.4f}  sd {sd:.4f}  se {se:.4f}   n={n}")
    print(f"     largest gap still allowed (upper 95%) = {hi:+.4f}")
    print(f"     n for 80% power at alpha=.05          = {need:.0f}")
    print("  the paper says 'roughly 85 participants'")
    json.dump(dict(scoring=A, gap_mean=float(m), gap_sd=float(sd), gap_se=float(se),
                   gap_upper95=float(hi), n_needed=float(need), n=int(n)),
              open(os.path.join(SCR, 't7hj2_close_two_gaps.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
