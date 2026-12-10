"""
ADVERSARIAL FRAGILITY TEST of the one surviving cell from the time-frequency sweep.
==================================================================================
FINDING UNDER TEST: in the strictest regime (zero-shot to an unseen odorant + acquisition-index
detrend), the TEXT-retrieval alignment is +0.077 (p<.0001 vs shuffle null) with post_T2 features
(post-stimulus split into 2 segments, 48d) but only +0.013 (ns, p=.62) with whole-trial features
(24d); paired diff +0.064, 95% CI [+.029,+.097], p=.0008.

WHY IT NEEDS THIS TEST: that cell emerged from a 12-variant x 4-regime x 2-metric sweep (96 cells).
It clears Bonferroni over the 11 pre-declared variants (p<.0045) but NOT over all 96 cells
(p<.00052), and it does not replicate in the other 3 regimes. This is structurally the same shape
as Kato's +0.138, which we rejected because it was a lone cell in a 5-window scan that died once the
window moved. Fairness demands we apply the SAME test to our own finding.

GRID (fragility dimensions that are arbitrary analyst choices):
  ridge alpha       : 10, 100 (default), 1000
  detrend order     : linear+quadratic (default) vs linear only
  segmentation      : whole (24d) | post_T2 even (48d) | post_T2 UNEVEN 0-1.5/1.5-3.85 (48d)
                      | post_T3 (72d)
  ladder            : the 7 intensity PHRASES vs 7 RANDOM unit vectors at the same rungs
                      (if random does just as well, the advantage is ORDINALITY, not language)
Regime is fixed to zs_detrend (the cell under test). NNULL=50 rating-shuffles per cell.

VERDICT RULE (declared before reading the output):
  ROBUST  = post_T2 text stays above its own shuffle null (p<.05) in EVERY alpha x detrend-order
            cell, AND the whole-vs-T2 gap keeps the same sign throughout.
  FRAGILE = it drops to null in any cell -> record as a sweep artifact, 'whole' stays the feature,
            and do NOT put it in the paper as a positive.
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
from t7hj2_timefreq_features import load_tv, _bp, CODEMAP, D
from t7hj2_intensity_text import LADDER, NRUNG, quantize, retrieve_levels
from scipy.stats import spearmanr, ttest_rel, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed

NNULL = 50
ALPHAS = [10.0, 100.0, 1000.0]
DORDERS = [2, 1]                       # 2 = linear+quadratic (default), 1 = linear only
SEGS = ['whole', 'T2even', 'T2uneven', 'T3']


def build_seg(trials, fs, tvec, seg):
    ipre = np.where(tvec < 0)[0]; ipost = np.where(tvec >= 0)[0]
    out = []
    for x in trials:
        if seg == 'whole':
            v = _bp(x, fs)
        elif seg == 'T2even':
            v = np.concatenate([_bp(x[:, s], fs) for s in np.array_split(ipost, 2)])
        elif seg == 'T2uneven':
            cut = np.searchsorted(tvec, 1.5)
            a = ipost[ipost < cut]; b = ipost[ipost >= cut]
            v = np.concatenate([_bp(x[:, a], fs), _bp(x[:, b], fs)])
        elif seg == 'T3':
            v = np.concatenate([_bp(x[:, s], fs) for s in np.array_split(ipost, 3)])
        out.append(v)
    return np.stack(out)


def resid(v, t, order):
    Z = np.vstack([np.ones_like(t)] + [t ** k for k in range(1, order + 1)]).T
    return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]


def zs_text(F, r, od, E, alpha):
    """leave-one-odorant-out zero-shot; return WITHIN-held-odorant mean Spearman of retrieved rung."""
    pf = []
    for H in (0, 1, 2):
        te = od == H
        tr = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)
        if te.sum() < 8 or tr.sum() < 20:
            continue
        sc = StandardScaler().fit(F[tr])
        m = Ridge(alpha=alpha).fit(sc.transform(F[tr]), E[quantize(r[tr])])
        lvl = retrieve_levels(m.predict(sc.transform(F[te])), E)
        if te.sum() >= 5:
            pf.append(spearmanr(lvl, r[te]).correlation)
    return float(np.nanmean(pf)) if len(pf) >= 2 else np.nan


def run_subject(p, E_text, E_rand, seed=0):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    r = ti[:, 2].astype(float); idx = ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    base = np.isfinite(r) & np.isfinite(idx) & (od >= 0)
    if base.sum() < 40 or len(set(od[base & (od < 3)])) < 3:
        return sid, None
    rng = np.random.default_rng(1000 + sid)
    res = {}
    for seg in SEGS:
        F0 = build_seg(trials, fs, tvec, seg)
        ok = base & np.isfinite(F0).all(1)
        o = np.argsort(idx[ok])
        Fo, ro, ido, odo = F0[ok][o], r[ok][o], idx[ok][o], od[ok][o]
        for dorder in DORDERS:
            Fd = np.column_stack([resid(Fo[:, j], ido, dorder) for j in range(Fo.shape[1])])
            rd = resid(ro, ido, dorder)
            for alpha in ALPHAS:
                for lname, E in (('text', E_text), ('rand', E_rand)):
                    key = f'{seg}|d{dorder}|a{alpha:g}|{lname}'
                    real = zs_text(Fd, rd, odo, E, alpha)
                    nul = np.nanmean([zs_text(Fd, rng.permutation(rd), odo, E, alpha)
                                      for _ in range(NNULL)])
                    res[key] = (real, float(nul))
    return sid, res


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_text = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    E_rand = np.random.default_rng(1).standard_normal((NRUNG, 384))
    E_rand /= np.linalg.norm(E_rand, axis=1, keepdims=True)
    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, E_text, E_rand) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    print(f"\n[T2 fragility test] {len(SID)} subjects | regime = zs_detrend | {NNULL} shuffles/cell")
    print(f"  grid: {len(SEGS)} segmentations x {len(DORDERS)} detrend orders x {len(ALPHAS)} alphas "
          f"x 2 ladders = {len(SEGS)*len(DORDERS)*len(ALPHAS)*2} cells\n")

    def col(key, i): return np.array([RES[s][key][i] for s in SID], float)
    out = {}
    for lname in ('text', 'rand'):
        print("=" * 108)
        print(f"  LADDER = {'7 intensity PHRASES (the claim)' if lname=='text' else '7 RANDOM vectors (ordinality-only control)'}")
        print("=" * 108)
        print(f"{'detrend':9s}{'alpha':>7s}  " + "".join(f"{s:>22s}" for s in SEGS))
        print(f"{'':16s}  " + "".join(f"{'rho  (p vs null)':>22s}" for _ in SEGS))
        for dorder in DORDERS:
            for alpha in ALPHAS:
                row = f"{('lin+quad' if dorder==2 else 'lin'):9s}{alpha:>7g}  "
                for seg in SEGS:
                    k = f'{seg}|d{dorder}|a{alpha:g}|{lname}'
                    v = col(k, 0); nl = col(k, 1)
                    ok = np.isfinite(v) & np.isfinite(nl)
                    p = ttest_rel(v[ok], nl[ok]).pvalue
                    mark = '*' if p < 0.05 else ' '
                    row += f"{v[ok].mean():>+13.3f} ({p:5.3f}){mark}"
                    out[k] = dict(rho=float(v[ok].mean()), null=float(nl[ok].mean()), p_null=float(p),
                                  p_zero=float(ttest_1samp(v[ok], 0).pvalue), n=int(ok.sum()))
                print(row)
        print()

    # gap whole -> T2even, every alpha x detrend cell
    print("=" * 108)
    print("  PAIRED GAP  T2even - whole  (text ladder), per cell")
    print("=" * 108)
    print(f"{'detrend':9s}{'alpha':>7s}{'whole':>10s}{'T2even':>10s}{'diff':>9s}{'paired p':>11s}{'sign':>7s}")
    signs = []
    for dorder in DORDERS:
        for alpha in ALPHAS:
            kw = f'whole|d{dorder}|a{alpha:g}|text'; kt = f'T2even|d{dorder}|a{alpha:g}|text'
            w = col(kw, 0); t = col(kt, 0); ok = np.isfinite(w) & np.isfinite(t)
            d = t[ok] - w[ok]; p = ttest_rel(t[ok], w[ok]).pvalue
            signs.append(np.sign(d.mean()))
            print(f"{('lin+quad' if dorder==2 else 'lin'):9s}{alpha:>7g}{w[ok].mean():>+10.3f}"
                  f"{t[ok].mean():>+10.3f}{d.mean():>+9.3f}{p:>11.4f}{'+' if d.mean()>0 else '-':>7s}")
    ncell = len(ALPHAS) * len(DORDERS)
    t2_sig = sum(1 for dorder in DORDERS for alpha in ALPHAS
                 if out[f'T2even|d{dorder}|a{alpha:g}|text']['p_null'] < 0.05)
    same_sign = int(abs(sum(signs)) == ncell)
    verdict = 'ROBUST' if (t2_sig == ncell and same_sign) else 'FRAGILE'
    print(f"\n[VERDICT] T2even text above its own null in {t2_sig}/{ncell} alpha x detrend cells; "
          f"gap sign consistent: {'yes' if same_sign else 'NO'}  ->  {verdict}")
    if verdict == 'FRAGILE':
        print("  => treat as a sweep artifact. 'whole' stays the feature; do NOT report as a positive.")
    else:
        print("  => survives the same fragility test that rejected Kato's +0.138. Check the 'rand' table:")
        print("     if rand ~= text, the gain is ORDINALITY (finer time -> better ordinal readout), not language.")
    json.dump(dict(n_subjects=len(SID), nnull=NNULL, alphas=ALPHAS, dorders=DORDERS, segs=SEGS,
                   verdict=verdict, cells=out),
              open(os.path.join(SCR, 't7hj2_T2_robustness.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_T2_robustness.json")


if __name__ == '__main__':
    main()
