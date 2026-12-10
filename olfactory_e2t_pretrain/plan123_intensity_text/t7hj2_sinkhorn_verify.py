"""
VERIFY the Plan-F positive before anyone builds on it.
======================================================
Plan F found that hubness-corrected retrieval (Sinkhorn OT with uniform rung marginals) rescues
open-vocabulary readout: with an UNSEEN phrase inventory the model reaches rho +0.054 (paraphrase)
and +0.061 (colloquial) in the strictest regime, using all 7 rungs, while the rung-shuffled gallery
control breaks. That would be the first functional role text has earned in this project — so it gets
audited before it is believed.

THE WEAKNESS BEING FIXED: the _SHUF control in Plan F used ONE fixed permutation shared by all
subjects. A single permutation can be partially order-preserving by luck, in which case the control
retains signal and the real-vs-control gap is understated — or, worse, a lucky-bad permutation makes
the gap look cleaner than it is. (Symptom already visible: cv paraphrase_SHUF scored +0.024 and was
starred.) The honest control is a DISTRIBUTION over permutations.

THREE AUDITS, all on the ridge + sinkhorn cell that produced the positive:
  1. PERMUTATION BAND    : 20 independent rung-permutations of each unseen gallery. The real value
                           must sit outside that band, and we report an exact percentile, not a star.
  2. RANDOM-GALLERY BAND : 20 galleries of 7 random unit vectors (no semantics, no order). Retrieval
                           indices are meaningless here, so this must sit at ~0. If it does not,
                           Sinkhorn's forced uniform marginals are manufacturing correlation and the
                           whole rule is invalid.
  3. SHUFFLED-RATING NULL: the standard null, kept for comparison.
Regimes cv / zs / zs_detrend. Ridge only (the contrastive arm was worse everywhere, so it is not
the claim). bal_axis is excluded: Plan F showed its permutation control does NOT break, so it is a
known-invalid rule and must not be reported as a result.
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
from t7hj2_intensity_text import load, feats_bp, quantize, LADDER, NRUNG, _resid
from t7hj2_timefreq_features import CODEMAP, D
from t7hj2_unseen_paraphrase import TEST_LADDERS
from t7hj2_hubness_and_contrastive import retrieve, metrics, ALPHA
from scipy.stats import spearmanr, ttest_rel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

NPERM = 20
NRANDGAL = 20
NNULL = 10
REGIMES = ['cv', 'zs', 'zs_detrend']


def run_subject(p, Gtr, GALS, seed=0):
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
    rng = np.random.default_rng(seed + 31 * sid)
    out = {}

    def run(Fx, rx, zs):
        acc = {g: [] for g in GALS}; tru = []
        splits = ([(np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3), od == H)
                   for H in (0, 1, 2)] if zs
                  else [(np.isin(np.arange(len(rx)), tr), np.isin(np.arange(len(rx)), te))
                        for tr, te in KFold(5, shuffle=True, random_state=0).split(Fx)])
        for trn, te in splits:
            if te.sum() < 5 or trn.sum() < 20:
                continue
            b = quantize(rx[trn])
            sc = StandardScaler().fit(Fx[trn])
            P = Ridge(alpha=ALPHA).fit(sc.transform(Fx[trn]), Gtr[b]).predict(sc.transform(Fx[te]))
            for g, Gg in GALS.items():
                acc[g].append(retrieve(P, Gg, 'sinkhorn'))
            tru.append(quantize(rx[te]))
        if len(tru) < 2:
            return None, None
        return acc, np.concatenate(tru)

    for regime in REGIMES:
        Fx, rx = F, r
        if regime.endswith('detrend'):
            Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
            rx = _resid(r, idx)
        zs = regime.startswith('zs')
        acc, tru = run(Fx, rx, zs)
        if acc is None:
            continue
        for g in GALS:
            out[f'{g}|{regime}'] = metrics(np.concatenate(acc[g]), tru)['rho']
        nl = []
        for _ in range(NNULL):
            a2, t2 = run(Fx, rng.permutation(rx), zs)
            if a2 is not None:
                nl.append({g: metrics(np.concatenate(a2[g]), t2)['rho'] for g in GALS})
        for g in GALS:
            out[f'NULL|{g}|{regime}'] = float(np.nanmean([x[g] for x in nl])) if nl else np.nan
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_train = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    Uf, sv, _ = np.linalg.svd(E_train.T, full_matrices=False)
    rank = int((sv > 1e-8).sum()); U = Uf[:, :rank]
    Gtr = E_train @ U
    rg = np.random.default_rng(2026)
    GALS = {'SEEN_train': Gtr}
    for name, phrases in TEST_LADDERS.items():
        Eg = enc.encode(phrases, normalize_embeddings=True).astype(np.float64) @ U
        GALS[name] = Eg
        for j in range(NPERM):                                  # audit 1: permutation band
            GALS[f'{name}#P{j:02d}'] = Eg[rg.permutation(NRUNG)]
    for j in range(NRANDGAL):                                   # audit 2: random-gallery band
        Er = rg.standard_normal((NRUNG, rank))
        GALS[f'RANDGAL#{j:02d}'] = Er / np.linalg.norm(Er, axis=1, keepdims=True)
    print(f"[verify Plan F] {len(subs)} subject files | rule = sinkhorn, ridge arm | rank={rank}")
    print(f"  audits: {NPERM} gallery permutations, {NRANDGAL} random galleries, "
          f"{NNULL} rating-shuffles\n", flush=True)

    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, Gtr, GALS) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    print(f"\n  usable subjects: {len(SID)}")

    def gm(k):
        v = np.array([RES[s][k] for s in SID if k in RES[s]], float)
        v = v[np.isfinite(v)]
        return v.mean() if len(v) else np.nan

    summary = {}
    for regime in REGIMES:
        print("\n" + "=" * 104)
        print(f"  regime = {regime}")
        print("=" * 104)
        rand_band = np.array([gm(f'RANDGAL#{j:02d}|{regime}') for j in range(NRANDGAL)])
        print(f"{'gallery':16s}{'real ρ':>9s}{'rating-null':>13s} | {'perm band (20 shuffles of the SAME phrases)':>50s}")
        print(f"{'':16s}{'':>9s}{'':>13s} | {'mean':>8s}{'range':>19s}{'real pctile':>13s}{'p':>9s}")
        for name in ['SEEN_train'] + list(TEST_LADDERS):
            real = gm(f'{name}|{regime}'); nul = gm(f'NULL|{name}|{regime}')
            if name == 'SEEN_train':
                print(f"{name:16s}{real:>+9.3f}{nul:>+13.3f} | {'(no permutation band: this is the seen ladder)':>50s}")
                summary.setdefault(regime, {})[name] = dict(real=float(real), rating_null=float(nul))
                continue
            band = np.array([gm(f'{name}#P{j:02d}|{regime}') for j in range(NPERM)])
            band = band[np.isfinite(band)]
            pct = 100.0 * np.mean(band < real)
            pval = (np.sum(band >= real) + 1) / (len(band) + 1)
            print(f"{name:16s}{real:>+9.3f}{nul:>+13.3f} | {band.mean():>+8.3f}"
                  f"{f'[{band.min():+.3f},{band.max():+.3f}]':>19s}{pct:>12.0f}%{pval:>9.3f}")
            summary.setdefault(regime, {})[name] = dict(
                real=float(real), rating_null=float(nul), perm_mean=float(band.mean()),
                perm_min=float(band.min()), perm_max=float(band.max()),
                percentile=float(pct), perm_p=float(pval))
        print(f"{'RANDOM galleries':16s}{'':>9s}{'':>13s} | {rand_band.mean():>+8.3f}"
              f"{f'[{rand_band.min():+.3f},{rand_band.max():+.3f}]':>19s}"
              f"   <- must be ~0, else sinkhorn manufactures correlation")
        summary[regime]['RANDGAL'] = dict(mean=float(rand_band.mean()), min=float(rand_band.min()),
                                          max=float(rand_band.max()))

    print("\n" + "=" * 104)
    print("  VERDICT")
    print("=" * 104)
    for regime in REGIMES:
        for name in TEST_LADDERS:
            s = summary[regime][name]; rgb = summary[regime]['RANDGAL']
            ok_perm = s['perm_p'] < 0.05
            ok_rand = abs(rgb['mean']) < 0.02
            v = ('CONFIRMED' if ok_perm and ok_rand else
                 ('perm ok but RANDOM-GALLERY BAND NOT ~0 -> rule suspect' if ok_perm else
                  'NOT above the permutation band -> not a real open-vocabulary readout'))
            print(f"  {regime:12s} {name:12s} real={s['real']:+.3f}  perm p={s['perm_p']:.3f}  "
                  f"randgal={rgb['mean']:+.3f}  ->  {v}")
    json.dump(dict(n_subjects=len(SID), nperm=NPERM, nrandgal=NRANDGAL, summary=summary),
              open(os.path.join(SCR, 't7hj2_sinkhorn_verify.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_sinkhorn_verify.json")


if __name__ == '__main__':
    main()
