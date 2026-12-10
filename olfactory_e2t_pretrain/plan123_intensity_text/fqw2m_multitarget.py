"""
fqw2m — INDEPENDENT REPLICATION TEST of the t7hj2 two-axis finding, on a newly unlocked dataset.
================================================================================================
t7hj2 gave the project's first two separable alignable axes (perceived intensity AND pleasantness,
single-trial, zero-shot to an unseen odorant, surviving magnitude and cross-model partials). That
rests on ONE dataset, and the proposed explanation is that its two ratings are decoupled (−0.037).
fqw2m tests both claims independently:
  * same lab, same paradigm family, same source-space OB/piriform ROIs, interleaved, confound-gate
    already PASSED — so a failure here would not be explained away by design differences;
  * 6 odorants instead of 3, so leave-one-odorant-out zero-shot has 6 folds instead of 3;
  * THREE per-trial subject-matched ratings instead of two — intensity, FAMILIARITY (a dimension
    the project has never had access to), pleasantness;
  * measured coupling: intensity-familiarity +0.378, intensity-pleasantness −0.174,
    familiarity-pleasantness +0.149. So the decoupling hypothesis makes a SHARP PREDICTION here:
    intensity and pleasantness should both be recoverable and separable (they are near-decoupled,
    like t7hj2), whereas FAMILIARITY should collapse into intensity once partialled (they are the
    most coupled pair). That is a falsifiable prediction, not a fishing expedition.

Protocol is byte-for-byte the t7hj2 one, including the corrections learned the hard way:
  * WITHIN-BLOCK scoring (per-fold Spearman averaged), never pooled — pooling across odorants with
    different rating offsets is a Simpson's-paradox trap that flips signs.
  * Regimes cv / detrend / zs / zs_detrend; zs_detrend is the only one that counts.
  * Shuffled-rating nulls; text ladders scored against 10 RANDOM code draws, never a single draw.
  * Cross-model partials in BOTH directions for every rating pair, plus a broadband-magnitude
    partial and the composite — the control that decided the t7hj2 result.
  * Any permutation p is computed only when the statistic is finite (the nan-star bug class).
"""
import os, json, warnings, numpy as np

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
from fqw2m_loader import list_subjects, load_subject
from t7hj2_intensity_text import LADDER, NRUNG, quantize, _resid
from scipy.stats import spearmanr, rankdata, ttest_1samp, ttest_rel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

ALPHA = 100.0
# NNULL matched permutation draws per cell. At the original 20 the null MEAN is itself noisy
# enough that the paired p-value of a borderline cell moves across .05 between reruns (Int-B1's
# composite went .072 -> .034 on an identical rerun). Raise it for the reported numbers.
NNULL = int(os.environ.get('NNULL', '20'))
NRAND = 10
REGIMES = ['cv', 'detrend', 'zs', 'zs_detrend']
DIMS = ['intensity', 'familiarity', 'pleasantness']
PLEASANT_LADDER = ["an extremely unpleasant, revolting smell", "a quite unpleasant, off-putting smell",
                   "a slightly unpleasant smell", "a neutral smell, neither pleasant nor unpleasant",
                   "a slightly pleasant smell", "a quite pleasant, agreeable smell",
                   "an extremely pleasant, delightful smell"]
FAMILIAR_LADDER = ["a completely unfamiliar smell I have never encountered",
                   "a very strange, foreign smell", "a mostly unfamiliar smell",
                   "a vaguely familiar smell", "a fairly familiar smell",
                   "a very familiar smell I know well", "a completely familiar everyday smell"]
LADDERS = {'intensity': LADDER, 'pleasantness': PLEASANT_LADDER, 'familiarity': FAMILIAR_LADDER}


def partial(a, b, ctrl):
    ra, rb = rankdata(a), rankdata(b)
    Z = np.column_stack([np.ones_like(ra)] + [rankdata(c) for c in ctrl])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return spearmanr(res(ra), res(rb)).correlation


def run_regime(F, mag, R, odor, acq, regime, E, axes, Erand, axrand):
    """R = {dim: ratings}. Returns nested metrics, WITHIN-BLOCK scored."""
    # INFOLD=1 fits the acquisition trend on the TRAINING trials of each split only, so no
    # held-out trial enters the detrend fit. INFOLD=0 reproduces the original convention
    # (detrend once over all trials, then split), which leaks the trend estimate.
    INFOLD = os.environ.get('INFOLD', '1') == '1'
    Fx, Rx, mg = F, dict(R), mag
    if regime.endswith('detrend') and not INFOLD:
        Fx = np.column_stack([_resid(F[:, j], acq) for j in range(F.shape[1])])
        Rx = {d: _resid(R[d], acq) for d in R}
        mg = _resid(mag, acq)
    if regime.startswith('zs'):
        splits = [(odor != o, odor == o) for o in np.unique(odor)]
    else:
        splits = [(np.isin(np.arange(len(mag)), tr), np.isin(np.arange(len(mag)), te))
                  for tr, te in KFold(5, shuffle=True, random_state=0).split(Fx)]
    acc = {}
    for trn, te in splits:
        if trn.sum() < 20 or te.sum() < 8:
            continue
        if regime.endswith('detrend') and INFOLD:
            Z = np.vstack([np.ones_like(acq), acq, acq ** 2]).T
            rin = lambda v: v - Z @ np.linalg.lstsq(Z[trn], v[trn], rcond=None)[0]
            Fx = np.column_stack([rin(F[:, j]) for j in range(F.shape[1])])
            Rx = {d: rin(R[d]) for d in R}
            mg = rin(mag)
        sc = StandardScaler().fit(Fx[trn])
        Ztr, Zte = sc.transform(Fx[trn]), sc.transform(Fx[te])
        preds = {d: np.asarray(Ridge(alpha=ALPHA).fit(Ztr, Rx[d][trn]).predict(Zte)).ravel()
                 for d in DIMS}
        for d in DIMS:
            y = Rx[d][te]
            acc.setdefault(f'{d}|raw', []).append(spearmanr(preds[d], y).correlation)
            acc.setdefault(f'{d}|mag', []).append(partial(preds[d], y, [mg[te]]))
            others = [o for o in DIMS if o != d]
            for o in others:
                acc.setdefault(f'{d}|xm_{o}', []).append(partial(preds[d], y, [preds[o]]))
            acc.setdefault(f'{d}|all', []).append(
                partial(preds[d], y, [mg[te]] + [preds[o] for o in others]))
            # text ladder vs random codes
            b = quantize(Rx[d][trn])
            Pt = Ridge(alpha=ALPHA).fit(Ztr, E[d][b]).predict(Zte)
            acc.setdefault(f'{d}|txt', []).append(spearmanr(Pt @ axes[d], y).correlation)
            rv = [spearmanr(Ridge(alpha=ALPHA).fit(Ztr, Er[b]).predict(Zte) @ ax, y).correlation
                  for Er, ax in zip(Erand, axrand)]
            acc.setdefault(f'{d}|rnd', []).append(np.nanmean(rv))
    if not acc:
        return None
    return {k: float(np.nanmean(v)) for k, v in acc.items()}


def run_subject(sd, E, axes, Erand, axrand, seed=0):
    try:
        d = load_subject(sd)
    except Exception as e:
        return os.path.basename(sd), None
    F = d['F']; mag = F.mean(1)
    R = {k: d[k].astype(float) for k in DIMS}
    # Subjects skip VAS responses, so ratings contain NaN. All THREE dimensions must be present on
    # the same trials: the cross-model partials require every dimension's prediction on one shared
    # trial set, so a per-dimension filter would silently misalign them.
    keep = np.isfinite(F).all(1) & np.isfinite(mag) & np.isfinite(d['acq'])
    for v in R.values():
        keep &= np.isfinite(v)
    F, mag, acq, odor = F[keep], mag[keep], d['acq'][keep], d['odor'][keep]
    R = {k: v[keep] for k, v in R.items()}
    if len(odor) < 40 or len(np.unique(odor)) < 4 or min(np.std(v) for v in R.values()) < 1e-9:
        return os.path.basename(sd), None
    o = np.argsort(acq)
    F, mag, acq, odor = F[o], mag[o], acq[o], odor[o]
    R = {k: v[o] for k, v in R.items()}
    # `hash()` on a str is salted per process (PYTHONHASHSEED), so the shuffled-rating nulls
    # were not reproducible across runs. Derive the seed from a stable digest instead.
    import hashlib
    stable = int(hashlib.md5(os.path.basename(sd).encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(stable % 10000 + seed)
    out = {f'corr_{a}_{b}': float(spearmanr(R[a], R[b]).correlation)
           for i, a in enumerate(DIMS) for b in DIMS[i + 1:]}
    for regime in REGIMES:
        real = run_regime(F, mag, R, odor, acq, regime, E, axes, Erand, axrand)
        if real is None:
            continue
        nulls = []
        for _ in range(NNULL):
            Rp = {k: rng.permutation(v) for k, v in R.items()}
            x = run_regime(F, mag, Rp, odor, acq, regime, E, axes, Erand, axrand)
            if x:
                nulls.append(x)
        for k, v in real.items():
            out[f'{k}|{regime}'] = v
            if nulls:
                out[f'NULL|{k}|{regime}'] = float(np.nanmean([x.get(k, np.nan) for x in nulls]))
    return os.path.basename(sd), out


def main():
    subs = list_subjects(int(os.environ.get("FQEXP", "2")))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E = {d: enc.encode(LADDERS[d], normalize_embeddings=True).astype(np.float64) for d in DIMS}
    axes = {d: (E[d][-1] - E[d][0]) / np.linalg.norm(E[d][-1] - E[d][0]) for d in DIMS}
    rg = np.random.default_rng(5)
    Erand, axrand = [], []
    for _ in range(NRAND):
        Er = rg.standard_normal((NRUNG, 384)); Er /= np.linalg.norm(Er, axis=1, keepdims=True)
        Erand.append(Er); axrand.append((Er[-1] - Er[0]) / np.linalg.norm(Er[-1] - Er[0]))
    exp = int(os.environ.get('FQEXP', '2'))
    print(f"[fqw2m exp_{exp} multi-target] {len(subs)} subject folders | "
          f"{NNULL} shuffled-rating nulls | {NRAND} random codes\n", flush=True)

    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(s, E, axes, Erand, axrand) for s in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    print(f"\n  usable subjects: {len(SID)}")
    for i, a in enumerate(DIMS):
        for b in DIMS[i + 1:]:
            v = np.array([RES[s][f'corr_{a}_{b}'] for s in SID], float)
            print(f"    rating coupling {a[:4]}-{b[:4]}: {np.nanmean(v):+.3f}")

    def gc(k):
        v = np.array([RES[s][k] for s in SID if k in RES[s]], float)
        return v[np.isfinite(v)]

    summary = {}
    for regime in REGIMES:
        print("\n" + "=" * 112)
        print(f"  regime = {regime}"
              f"{'   ← the only one that counts' if regime == 'zs_detrend' else ''}")
        print("=" * 112)
        print(f"{'target':14s}{'raw':>9s}{'null':>8s}{'p':>8s} | {'|magnitude':>12s}{'p':>8s} | "
              f"{'|other models':>15s}{'p':>8s} | {'|ALL':>8s}{'p':>8s} | {'txt':>8s}{'rnd':>8s}{'gap p':>8s}")
        for d in DIMS:
            v = gc(f'{d}|raw|{regime}'); nl = gc(f'NULL|{d}|raw|{regime}')
            if not len(v):
                continue
            pn = ttest_rel(v, nl).pvalue if len(v) == len(nl) else np.nan
            mg = gc(f'{d}|mag|{regime}')
            xms = [gc(f'{d}|xm_{o}|{regime}') for o in DIMS if o != d]
            xm = np.nanmean(xms, axis=0) if all(len(x) == len(v) for x in xms) else np.array([np.nan])
            al = gc(f'{d}|all|{regime}')
            # Every metric has a matched shuffled-rating null stored as NULL|<metric>; the original
            # only read the one for `raw` and tested the partials against ZERO, which is the wrong
            # floor for a leave-one-odorant-out partial. Use the matched null wherever it exists.
            def p_vs_null(v, key):
                nlk = gc(f'NULL|{key}')
                if len(nlk) == len(v) and len(v) > 2:
                    return float(ttest_rel(v, nlk).pvalue)
                return float(ttest_1samp(v, 0).pvalue) if len(v) > 2 else np.nan
            p_all_v = p_vs_null(al, f'{d}|all|{regime}')
            xmf = xm[np.isfinite(xm)]
            xmn = np.nanmean([gc(f'NULL|{d}|xm_{o}|{regime}') for o in DIMS if o != d], axis=0)
            p_xm = (float(ttest_rel(xmf, xmn[np.isfinite(xm)]).pvalue)
                    if np.size(xmn) == np.size(xm) and len(xmf) > 2
                    else float(ttest_1samp(xmf, 0).pvalue))
            tx = gc(f'{d}|txt|{regime}'); rn = gc(f'{d}|rnd|{regime}')
            pg = ttest_rel(tx, rn).pvalue if len(tx) == len(rn) and len(tx) > 2 else np.nan
            print(f"{d:14s}{v.mean():>+9.3f}{nl.mean():>+8.3f}{pn:>8.4f} | "
                  f"{mg.mean():>+12.3f}{p_vs_null(mg, f'{d}|mag|{regime}'):>8.4f} | "
                  f"{np.nanmean(xm):>+15.3f}{p_xm:>8.4f} | "
                  f"{al.mean():>+8.3f}{p_all_v:>8.4f} | "
                  f"{tx.mean():>+8.3f}{rn.mean():>+8.3f}{pg:>8.4f}")
            summary.setdefault(regime, {})[d] = dict(
                raw=float(v.mean()), null=float(nl.mean()), p_null=float(pn),
                mag=float(mg.mean()), xmodel=float(np.nanmean(xm)), allctrl=float(al.mean()),
                p_all=float(p_all_v),
                txt=float(tx.mean()), rnd=float(rn.mean()), p_gap=float(pg))

    print("\n" + "=" * 112)
    print("  ★ SEPARABILITY MATRIX (zs_detrend) — does each axis survive EACH other axis's model?")
    print("=" * 112)
    print(f"{'target':14s}" + "".join(f"{('| ' + o[:11]):>16s}" for o in DIMS))
    for d in DIMS:
        row = f"{d:14s}"
        for o in DIMS:
            if o == d:
                row += f"{'—':>16s}"; continue
            v = gc(f'{d}|xm_{o}|zs_detrend')
            p = ttest_1samp(v, 0).pvalue if len(v) > 2 else np.nan
            row += f"{v.mean():>+10.3f}({p:4.3f})"
        print(row)
    print("\n  PREDICTION UNDER TEST: intensity & pleasantness (coupling −0.174) should each survive")
    print("  the other; FAMILIARITY (coupling +0.378 with intensity) should collapse when intensity")
    print("  is partialled out. If familiarity survives too, the decoupling account is incomplete.")
    json.dump(dict(n_subjects=len(SID), summary=summary),
              open(os.path.join(SCR, f'fqw2m_multitarget_exp{os.environ.get("FQEXP","2")}.json'), 'w'), indent=2)
    print(f"\n[saved] fqw2m_multitarget.json")


if __name__ == '__main__':
    main()
