"""
Is the 24-d band-power model just "square the signal, average it, bigger number = bigger response"?
===================================================================================================
User's question: since time resolution turned out not to matter, isn't the whole feature equivalent to
squaring the signal and averaging it -- i.e. one scalar per trial, "whoever's number is bigger had the
bigger response"? Mechanically, log band-power IS log(mean squared amplitude) within a frequency band,
so the intuition is right at that level. The open question is whether the SPECTRAL DECOMPOSITION and
the SIGNED ridge weighting add anything beyond a single broadband scalar.

Tested here, cheapest-first:
  MODEL-FREE scalars (NO training at all -- just Spearman(scalar, rating)):
    sq_1d     : log(mean(x^2)) over all 4 channels and all time  <-- the user's literal proposal
    sq_4d_bestch : same but the single best channel (per prior ablation, bulb dominates)
    gamma_1d  : log(low-gamma 30-50 Hz power) averaged over channels
  RIDGE features (trained):
    whole24   : the audited 6 bands x 4 ch log band-power (BASELINE)
    sq_4d     : per-channel log(mean(x^2)) only, 4 dims
    sq_1d     : the single broadband scalar, 1 dim
Regimes match the rest of the project: direct/cv, detrend, within-held-odorant (zs), zs+detrend.

DIAGNOSTICS that answer the question directly:
  (a) Spearman(ridge24 prediction, broadband scalar) -- if ~1.0 the model IS computing total power;
      if low, the spectral weighting is doing real work.
  (b) per-band model-free Spearman(log band power, rating) WITH SIGN -- if bands disagree in sign,
      summing them (= total power) must cancel, which is exactly why 24-d beats 1-d.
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
from t7hj2_timefreq_features import load_tv, _bp, build, eval_cell, CODEMAP, D, NPERSEG
from t7hj2_intensity_text import BANDS, LADDER, _resid
from scipy.signal import welch
from scipy.stats import spearmanr, ttest_rel, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

NNULL = 20
ALPHA = 100.0
BANDNAMES = ['delta 1-4', 'theta 4-8', 'alpha 8-13', 'beta 13-30', 'gamma 30-50', 'hi-γ 50-90']


def scalars(trials, fs, tvec):
    """Per-trial model-free scalars, post-stimulus only (0..3.85 s)."""
    ip = np.where(tvec >= 0)[0]
    sq1, sq4, gam, bands = [], [], [], []
    for x in trials:
        xp = x[:, ip]
        xp = xp - xp.mean(1, keepdims=True)                       # remove DC so x^2 = variance
        sq1.append(np.log(np.mean(xp ** 2) + 1e-24))              # literally: square, average, one number
        sq4.append(np.log(np.mean(xp ** 2, axis=1) + 1e-24))      # per channel
        f, p = welch(xp, fs=fs, nperseg=min(NPERSEG, xp.shape[1]), axis=1)
        bp = np.array([np.log(p[:, (f >= lo) & (f < hi)].mean(1) + 1e-24).mean() for lo, hi in BANDS])
        bands.append(bp)                                          # 6 band scalars (ch-averaged)
        gam.append(bp[4])                                         # low gamma 30-50
    return np.array(sq1), np.stack(sq4), np.array(gam), np.stack(bands)


def mf_rho(s, r, od, within, dt, idx):
    """Model-free Spearman. within=True -> mean within each odorant (zs analogue)."""
    if dt:
        s = _resid(s.astype(float), idx); r = _resid(r.astype(float), idx)
    if not within:
        return spearmanr(s, r).correlation
    v = [spearmanr(s[od == H], r[od == H]).correlation for H in (0, 1, 2) if (od == H).sum() >= 5]
    return float(np.nanmean(v)) if len(v) >= 2 else np.nan


def run_subject(p, E_text, seed=0):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    r = ti[:, 2].astype(float); idx = ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0)
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    sq1, sq4, gam, bands = scalars(trials, fs, tvec)
    F24 = build(trials, fs, tvec, 'whole')
    m = ok & np.isfinite(F24).all(1) & np.isfinite(sq1) & np.isfinite(sq4).all(1)
    o = np.argsort(idx[m])
    sq1, sq4, gam, bands = sq1[m][o], sq4[m][o], gam[m][o], bands[m][o]
    F24, rr, ii, oo = F24[m][o], r[m][o], idx[m][o], od[m][o]
    rng = np.random.default_rng(500 + sid)
    out = {}
    # ---- model-free scalars (no training)
    bestch = int(np.nanargmax([abs(mf_rho(sq4[:, c], rr, oo, False, True, ii)) for c in range(sq4.shape[1])]))
    for nm, s in (('mf_sq1d', sq1), ('mf_sq1d_bestch', sq4[:, bestch]), ('mf_gamma1d', gam)):
        for tag, within, dt in (('direct', False, False), ('detrend', False, True),
                                ('zs', True, False), ('zs_detrend', True, True)):
            real = mf_rho(s, rr, oo, within, dt, ii)
            nul = np.nanmean([mf_rho(s, rng.permutation(rr), oo, within, dt, ii) for _ in range(NNULL)])
            out[f'{nm}|{tag}'] = (float(real), float(nul))
    # ---- per-band model-free (sign structure), detrended
    for b, bn in enumerate(BANDNAMES):
        out[f'band{b}|detrend'] = (float(mf_rho(bands[:, b], rr, oo, False, True, ii)), 0.0)
        out[f'band{b}|zs_detrend'] = (float(mf_rho(bands[:, b], rr, oo, True, True, ii)), 0.0)
    # ---- ridge features
    for nm, F in (('ridge_whole24', F24), ('ridge_sq4d', sq4), ('ridge_sq1d', sq1[:, None])):
        for reg in ('cv', 'detrend', 'zs', 'zs_detrend'):
            d = eval_cell(F, rr, oo, ii, reg, E_text, seed + 7 * sid)
            k = 'num_w' if reg.startswith('zs') else 'num'
            out[f'{nm}|{reg}'] = (d[k], d[k + '_null'])
    # ---- diagnostic (a): is the 24-d ridge prediction just total power?
    pred = np.zeros(len(rr))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(F24):
        sc = StandardScaler().fit(F24[tr])
        pred[te] = Ridge(alpha=ALPHA).fit(sc.transform(F24[tr]), rr[tr]).predict(sc.transform(F24[te]))
    out['diag_pred_vs_totalpower'] = (float(spearmanr(pred, sq1).correlation), 0.0)
    out['diag_pred_vs_gamma'] = (float(spearmanr(pred, gam).correlation), 0.0)
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_text = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, E_text) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    print(f"\n[is it just total power?] {len(SID)} subjects | post-stimulus 0..3.85 s | {NNULL} shuffles\n")

    def c(k, i=0):
        v = np.array([RES[s][k][i] for s in SID], float); return v[np.isfinite(v)]

    def row(label, key, dims, trained):
        cells = []
        for tag in ('direct' if key.startswith('mf_') else 'cv', 'detrend',
                    'zs', 'zs_detrend'):
            kk = f'{key}|{tag}'
            v = c(kk, 0); nl = c(kk, 1)
            p = ttest_rel(v, nl).pvalue if (len(v) == len(nl) and np.any(nl != 0)) else ttest_1samp(v, 0).pvalue
            cells.append(f"{v.mean():>+7.3f}({p:5.3f})")
        print(f"{label:26s}{dims:>5s}{trained:>10s}  " + " ".join(cells))

    print("=" * 104)
    print("  numeric Spearman ρ  (p vs shuffle-rating null)      cv/direct        detrend             zs      zs+detrend")
    print("=" * 104)
    row('RIDGE 24-d band-power', 'ridge_whole24', '24', 'trained')
    row('RIDGE per-ch total power', 'ridge_sq4d', '4', 'trained')
    row('RIDGE broadband scalar', 'ridge_sq1d', '1', 'trained')
    print('-' * 104)
    row('MODEL-FREE broadband x^2', 'mf_sq1d', '1', 'NO')
    row('MODEL-FREE best channel', 'mf_sq1d_bestch', '1', 'NO')
    row('MODEL-FREE low-gamma only', 'mf_gamma1d', '1', 'NO')

    print("\n" + "=" * 104)
    print("  WHY: per-band model-free Spearman WITH SIGN (ch-averaged log band power vs rating)")
    print("=" * 104)
    print(f"{'band':14s}{'detrend ρ':>12s}{'p':>9s}{'zs_detrend ρ':>15s}{'p':>9s}")
    for b, bn in enumerate(BANDNAMES):
        v1 = c(f'band{b}|detrend', 0); v2 = c(f'band{b}|zs_detrend', 0)
        print(f"{bn:14s}{v1.mean():>+12.3f}{ttest_1samp(v1,0).pvalue:>9.4f}"
              f"{v2.mean():>+15.3f}{ttest_1samp(v2,0).pvalue:>9.4f}")
    signs = [np.sign(c(f'band{b}|detrend', 0).mean()) for b in range(6)]
    print(f"  -> band signs: {['+' if s>0 else '-' for s in signs]}  "
          f"({'MIXED => summing bands cancels, so 1-d total power must lose' if len(set(signs))>1 else 'all same sign'})")

    d1 = c('diag_pred_vs_totalpower', 0); d2 = c('diag_pred_vs_gamma', 0)
    print("\n" + "=" * 104)
    print("  DIAGNOSTIC: what is the trained 24-d ridge actually computing?")
    print("=" * 104)
    print(f"  Spearman(ridge24 prediction, broadband total power) = {d1.mean():+.3f}  "
          f"(|ρ|>0.9 would mean 'it IS total power')")
    print(f"  Spearman(ridge24 prediction, low-gamma power)       = {d2.mean():+.3f}")
    json.dump({k: [float(np.nanmean([RES[s][k][0] for s in SID]))] for k in RES[SID[0]]},
              open(os.path.join(SCR, 't7hj2_is_it_just_total_power.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_is_it_just_total_power.json")
    print("[read] If the model-free broadband scalar ~ the 24-d ridge, the honest description is "
          "'EEG total power tracks perceived intensity' and no model is needed. If it is much weaker "
          "AND the band signs are mixed, then the spectral decomposition + signed weighting is doing "
          "real work, and 'square-and-average' is NOT equivalent.")


if __name__ == '__main__':
    main()
