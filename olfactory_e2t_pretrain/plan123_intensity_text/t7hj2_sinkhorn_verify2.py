"""
VERIFY-2: the Plan-F open-vocabulary positive, at a permutation resolution that can actually
support the claim.
==========================================================================================
Verify-1 (20 permutations) reported 5/6 cells "CONFIRMED", but that verdict does not hold up:
  * p = 0.048 is the FLOOR of a 20-permutation test ((0+1)/(20+1) = 0.0476). It means only
    "beat all 20", not "p = .048".
  * The real value merely grazed the top of the band: cv paraphrase +0.088 vs band max +0.085;
    zs_detrend paraphrase +0.054 vs band max +0.052. With 20 draws the band maximum is itself a
    very noisy statistic, so a wider draw could easily swallow the effect.
  * 6 cells were tested; Bonferroni needs p < .0083, which 20 permutations cannot reach even in
    principle.
  * zs_detrend colloquial already failed (p = .095).
The band is wide for a structural reason, not a numerical one: a random permutation of 7 rungs has
Spearman-with-identity SD ~ 1/sqrt(6) = 0.41, so some permutations are near-order-preserving by luck
and retain most of the effect. Band SD ~ 0.41 x real, which is exactly what we observed (~0.045).
Therefore the right test is the real value against the WHOLE band distribution, at high resolution.

WHAT PASSED AND IS NOT RE-LITIGATED HERE: the random-gallery audit. 20 galleries of semantics-free
random vectors gave +0.003/+0.008/+0.007 across regimes, i.e. Sinkhorn's uniform marginals do NOT
manufacture correlation. That validates the retrieval RULE; this script only re-tests the EFFECT.
(bal_axis stays excluded — its permutation control provably does not break.)

THIS RUN: 200 permutations per unseen gallery -> exact permutation p down to 1/201 = .005, plus a
z-score against the band and an explicit Bonferroni threshold for the 6 tested cells. Shuffled-rating
nulls are computed for the real galleries only (permutation galleries do not need them), which is
what buys the 10x permutation resolution at similar cost.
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
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

NPERM = 200
NNULL = 10
REGIMES = ['cv', 'zs', 'zs_detrend']
NCELLS = len(REGIMES) * len(TEST_LADDERS)          # 6 tested cells -> Bonferroni denominator


def run_subject(p, Gtr, REAL, PERMS, seed=0):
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
    rng = np.random.default_rng(seed + 97 * sid)
    out = {}

    def predict_blocks(Fx, rx, zs):
        """-> list of (P_test, true_rung_test)"""
        blocks = []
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
            blocks.append((P, quantize(rx[te])))
        return blocks

    def score(blocks, G):
        if len(blocks) < 2:
            return np.nan
        pr = np.concatenate([retrieve(P, G, 'sinkhorn') for P, _ in blocks])
        tv = np.concatenate([t for _, t in blocks])
        return metrics(pr, tv)['rho']

    for regime in REGIMES:
        Fx, rx = F, r
        if regime.endswith('detrend'):
            Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
            rx = _resid(r, idx)
        zs = regime.startswith('zs')
        blocks = predict_blocks(Fx, rx, zs)
        if len(blocks) < 2:
            continue
        for name, G in REAL.items():
            out[f'{name}|{regime}'] = score(blocks, G)
        for name, Gs in PERMS.items():                       # 200 permutations per unseen ladder
            out[f'PERM|{name}|{regime}'] = [score(blocks, G) for G in Gs]
        nl = {n: [] for n in REAL}
        for _ in range(NNULL):
            nb = predict_blocks(Fx, rng.permutation(rx), zs)
            for name, G in REAL.items():
                nl[name].append(score(nb, G))
        for name in REAL:
            out[f'NULL|{name}|{regime}'] = float(np.nanmean(nl[name]))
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
    rg = np.random.default_rng(555)
    REAL = {'SEEN_train': Gtr}
    PERMS = {}
    for name, phrases in TEST_LADDERS.items():
        Eg = enc.encode(phrases, normalize_embeddings=True).astype(np.float64) @ U
        REAL[name] = Eg
        PERMS[name] = [Eg[rg.permutation(NRUNG)] for _ in range(NPERM)]
    print(f"[verify-2] {len(subs)} subject files | sinkhorn + ridge | rank={rank} | "
          f"{NPERM} permutations/gallery | {NNULL} rating-shuffles")
    print(f"  Bonferroni over {NCELLS} tested cells -> a cell needs permutation p < {0.05/NCELLS:.4f} "
          f"(reachable: floor is {1/(NPERM+1):.4f})\n", flush=True)

    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, Gtr, REAL, PERMS) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    print(f"\n  usable subjects: {len(SID)}")

    def gm(k):
        v = np.array([RES[s][k] for s in SID if k in RES[s]], float)
        v = v[np.isfinite(v)]
        return v.mean() if len(v) else np.nan

    summary = {}
    thr = 0.05 / NCELLS
    for regime in REGIMES:
        print("\n" + "=" * 108)
        print(f"  regime = {regime}")
        print("=" * 108)
        print(f"{'gallery':14s}{'real ρ':>9s}{'ratNull':>9s} | {'perm mean':>10s}{'perm SD':>9s}"
              f"{'perm 95%':>10s}{'perm max':>10s}{'z':>7s}{'exact p':>9s}{'Bonf':>7s}")
        sn = gm(f'SEEN_train|{regime}')
        print(f"{'SEEN_train':14s}{sn:>+9.3f}{gm(f'NULL|SEEN_train|{regime}'):>+9.3f} | "
              f"{'(seen ladder — no permutation band)':>55s}")
        for name in TEST_LADDERS:
            real = gm(f'{name}|{regime}')
            band = np.array([np.nanmean([RES[s][f'PERM|{name}|{regime}'][j]
                                         for s in SID if f'PERM|{name}|{regime}' in RES[s]])
                             for j in range(NPERM)], float)
            band = band[np.isfinite(band)]
            z = (real - band.mean()) / (band.std(ddof=1) + 1e-12)
            pv = (np.sum(band >= real) + 1) / (len(band) + 1)
            print(f"{name:14s}{real:>+9.3f}{gm(f'NULL|{name}|{regime}'):>+9.3f} | "
                  f"{band.mean():>+10.3f}{band.std(ddof=1):>9.3f}"
                  f"{np.percentile(band,95):>+10.3f}{band.max():>+10.3f}{z:>7.2f}{pv:>9.4f}"
                  f"{'PASS' if pv < thr else 'fail':>7s}")
            summary.setdefault(regime, {})[name] = dict(
                real=float(real), perm_mean=float(band.mean()), perm_sd=float(band.std(ddof=1)),
                perm_p95=float(np.percentile(band, 95)), perm_max=float(band.max()),
                z=float(z), p=float(pv), passes_bonferroni=bool(pv < thr))

    print("\n" + "=" * 108)
    print(f"  VERDICT   (Bonferroni threshold p < {thr:.4f} over {NCELLS} cells)")
    print("=" * 108)
    npass = 0
    for regime in REGIMES:
        for name in TEST_LADDERS:
            s = summary[regime][name]
            npass += int(s['passes_bonferroni'])
            print(f"  {regime:12s}{name:14s} real={s['real']:+.3f}  z={s['z']:+.2f}  "
                  f"p={s['p']:.4f}  ->  {'PASSES' if s['passes_bonferroni'] else 'does NOT pass'}")
    strict = [summary['zs_detrend'][n]['passes_bonferroni'] for n in TEST_LADDERS]
    print(f"\n  {npass}/{NCELLS} cells clear Bonferroni; strictest regime (zs_detrend): "
          f"{sum(strict)}/{len(strict)} galleries.")
    print("  Open-vocabulary readout counts as REAL only if it holds in zs_detrend — the other")
    print("  regimes carry the pre-stimulus drift leak we documented earlier.")
    json.dump(dict(n_subjects=len(SID), nperm=NPERM, n_cells=NCELLS, bonferroni=thr,
                   summary=summary), open(os.path.join(SCR, 't7hj2_sinkhorn_verify2.json'), 'w'),
              indent=2)
    print(f"\n[saved] t7hj2_sinkhorn_verify2.json")


if __name__ == '__main__':
    main()
