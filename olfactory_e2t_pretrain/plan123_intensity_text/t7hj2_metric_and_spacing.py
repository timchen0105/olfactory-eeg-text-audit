"""
PLAN C (timidity-proof ordinal metrics) + PLAN E (does language supply METRIC structure?).
==========================================================================================
PLAN C. Our ordinal MAE is broken: with 7 rank-balanced rungs, an always-answer-the-middle
predictor scores MAE = (3+2+1+0+1+2+3)/7 = 1.71, beating text (1.91) and random (2.23) while
carrying zero information. So text's "MAE advantage" only measured how close it sits to the
do-nothing baseline. Three repairs, all reported on the SAME predictions:
  MAE        : the broken original, for reference
  SKILL      : 1 - MAE_model / MAE_always-middle  -> the do-nothing baseline scores exactly 0
  MACRO-MAE  : mean over rungs of the within-rung MAE -> answering the middle is punished at the
               extremes (rungs 0 and 6 each contribute an error of 3), so timidity cannot win
  CAL-MAE    : rank-calibrate the continuous score to the target rung distribution FIRST, which
               removes the timidity degree of freedom, then score MAE -> pure ordering ability
An ALWAYS-MIDDLE pseudo-predictor is included as an explicit row so every metric can be checked
against it. If text's MAE lead disappears under SKILL/MACRO/CAL, the repair is validated and the
"language helps retrieval smoothness" claim is dead for good.

PLAN E. Human intensity words are not equally spaced ("faint"->"mild" is a smaller semantic step
than "strong"->"overpowering"), whereas an integer code 0..6 forces equal spacing. If SBERT's
spacing matches the psychophysics better than equal spacing does, then language contributes METRIC
structure (not just order) -- a dimension we have never tested and the one remaining way the
embedding could earn its place.
  E1 (no EEG): project the 7 phrases onto the intensity axis -> 1-D coordinates. Compare those
       against the EMPIRICAL spacing (mean z-scored rating per rung, averaged over subjects) and
       against equal spacing. Does language know the metric structure of intensity?
  E2 (with EEG): use each spacing as the ridge target -- equal / SBERT / oracle(empirical) --
       and score Spearman (order only) AND Pearson (metric-sensitive) against the true rating.
       If SBERT beats equal on Pearson, the embedding supplies calibration the integer cannot.

Features = the audited 24-d whole-trial band-power. Regimes cv / detrend / zs / zs_detrend.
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
from scipy.stats import spearmanr, pearsonr, ttest_rel, rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

ALPHA = 100.0
NRAND = 5
REGIMES = ['cv', 'detrend', 'zs', 'zs_detrend']
MID = (NRUNG - 1) / 2.0


def _fp(Ftr, Ttr, Fte):
    sc = StandardScaler().fit(Ftr)
    return Ridge(alpha=ALPHA).fit(sc.transform(Ftr), Ttr).predict(sc.transform(Fte))


def rank_calibrate(score, nb=NRUNG):
    """Force the predicted rung distribution to be balanced -> removes the timidity DOF."""
    order = np.argsort(np.argsort(score))
    return np.floor(order / len(score) * nb).astype(int).clip(0, nb - 1)


def ordinal_metrics(pred_rung, cal_rung, true_rung):
    mae = np.abs(pred_rung - true_rung).mean()
    mid = np.abs(MID - true_rung).mean()                       # always-answer-the-middle baseline
    macro = np.nanmean([np.abs(pred_rung[true_rung == k] - k).mean()
                        for k in range(NRUNG) if (true_rung == k).sum() > 0])
    return dict(mae=float(mae), skill=float(1 - mae / (mid + 1e-12)), macro=float(macro),
                cal_mae=float(np.abs(cal_rung - true_rung).mean()))


def predict_code(F, r, od, E, regime):
    """-> (continuous score, discrete rung, true rung) aligned to the scored trials."""
    n = len(r); dim = 1 if E is None else E.shape[1]
    if regime.startswith('zs'):
        sc_, rg_, tr_ = [], [], []
        for H in (0, 1, 2):
            te = od == H
            trn = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)
            if te.sum() < 8 or trn.sum() < 20:
                continue
            b = quantize(r[trn])
            T = b.astype(float)[:, None] if E is None else E[b]
            P = np.atleast_2d(_fp(F[trn], T, F[te])).reshape(te.sum(), dim)
            if E is None:
                s = P.ravel(); g = np.clip(np.rint(s), 0, NRUNG - 1)
            else:
                ax = E[-1] - E[0]; ax = ax / np.linalg.norm(ax)
                s = P @ ax; g = retrieve_levels(P, E)
            sc_.append(s); rg_.append(g); tr_.append(quantize(r[te]))
        if not sc_:
            return None
        return np.concatenate(sc_), np.concatenate(rg_), np.concatenate(tr_)
    b = quantize(r); P = np.zeros((n, dim))
    for trn, te in KFold(5, shuffle=True, random_state=0).split(F):
        T = b[trn].astype(float)[:, None] if E is None else E[b[trn]]
        P[te] = np.atleast_2d(_fp(F[trn], T, F[te])).reshape(len(te), dim)
    if E is None:
        s = P.ravel(); g = np.clip(np.rint(s), 0, NRUNG - 1)
    else:
        ax = E[-1] - E[0]; ax = ax / np.linalg.norm(ax)
        s = P @ ax; g = retrieve_levels(P, E)
    return s, g, b


def run_subject(p, CODES, SPACINGS):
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
    rz = (r - r.mean()) / (r.std() + 1e-12)
    bq = quantize(r)
    out = {'emp_spacing': [float(rz[bq == k].mean()) if (bq == k).sum() else np.nan
                           for k in range(NRUNG)]}
    for regime in REGIMES:
        Fx, rx = F, r
        if regime.endswith('detrend'):
            Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
            rx = _resid(r, idx)
        # ---- PLAN C: ordinal metrics per target code
        for name, E in CODES.items():
            got = predict_code(Fx, rx, od, E, regime)
            if got is None:
                continue
            s, g, b = got
            out[f'C|{name}|{regime}'] = {**ordinal_metrics(g, rank_calibrate(s), b),
                                         'rho': float(spearmanr(s, b).correlation)}
        # always-answer-the-middle pseudo-predictor (uses the same true rungs)
        got = predict_code(Fx, rx, od, CODES['text'], regime)
        if got is not None:
            _, _, b = got
            mid = np.full(len(b), MID)
            out[f'C|ALWAYS_MID|{regime}'] = {**ordinal_metrics(mid, mid, b), 'rho': 0.0}
        # ---- PLAN E2: spacing as the ridge target
        for sname, sv in SPACINGS.items():
            if regime.startswith('zs'):
                pr, tv = [], []
                for H in (0, 1, 2):
                    te = od == H
                    trn = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)
                    if te.sum() < 8 or trn.sum() < 20:
                        continue
                    pr.append(_fp(Fx[trn], sv[quantize(rx[trn])], Fx[te])); tv.append(rx[te])
                if len(tv) < 2:
                    continue
                sp = np.nanmean([spearmanr(a, t).correlation for a, t in zip(pr, tv)])
                pe = np.nanmean([pearsonr(a, t)[0] for a, t in zip(pr, tv)])
            else:
                pred = np.zeros(len(rx))
                for trn, te in KFold(5, shuffle=True, random_state=0).split(Fx):
                    pred[te] = _fp(Fx[trn], sv[quantize(rx[trn])], Fx[te])
                sp = spearmanr(pred, rx).correlation; pe = pearsonr(pred, rx)[0]
            out[f'E|{sname}|{regime}'] = dict(spearman=float(sp), pearson=float(pe))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_text = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    CODES = {'text': E_text, 'ordinal_1d': None}
    for i in range(NRAND):
        Er = np.random.default_rng(1000 + i).standard_normal((NRUNG, 384))
        CODES[f'rand{i:02d}'] = Er / np.linalg.norm(Er, axis=1, keepdims=True)

    # ---- PLAN E1: the three candidate spacings ----------------------------------
    ax = E_text[-1] - E_text[0]; ax /= np.linalg.norm(ax)
    sb = E_text @ ax                                     # SBERT 1-D coordinate per phrase
    sb = (sb - sb.min()) / (sb.max() - sb.min()) * (NRUNG - 1)
    eq = np.arange(NRUNG, dtype=float)
    print(f"[Plan C + E] {len(subs)} subject files | {NRAND} random codes | always-middle baseline included\n")
    print("PLAN E1 — spacing of the 7 phrases along the SBERT intensity axis")
    print(f"{'rung':>5s}{'phrase':>52s}{'equal':>8s}{'SBERT':>8s}")
    for k in range(NRUNG):
        print(f"{k:>5d}{LADDER[k][:50]:>52s}{eq[k]:>8.2f}{sb[k]:>8.2f}")
    mono = np.all(np.diff(sb) > 0)
    print(f"  SBERT coordinates monotonically increasing with rung: {mono}")

    SPACINGS = {'equal': eq, 'sbert': sb}
    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, CODES, SPACINGS) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    emp = np.nanmean([RES[s]['emp_spacing'] for s in SID], axis=0)
    empn = (emp - emp.min()) / (emp.max() - emp.min()) * (NRUNG - 1)
    print(f"\n  EMPIRICAL spacing (mean z-rating per rung, {len(SID)} subj, rescaled): "
          + " ".join(f"{v:.2f}" for v in empn))
    print(f"  SBERT   spacing                                          : "
          + " ".join(f"{v:.2f}" for v in sb))
    print(f"  EQUAL   spacing                                          : "
          + " ".join(f"{v:.2f}" for v in eq))
    r_sb = pearsonr(sb, empn)[0]; r_eq = pearsonr(eq, empn)[0]
    d_sb = np.abs(sb - empn).mean(); d_eq = np.abs(eq - empn).mean()
    print(f"  match to empirical:  SBERT r={r_sb:+.4f} (mean|Δ|={d_sb:.3f})   "
          f"EQUAL r={r_eq:+.4f} (mean|Δ|={d_eq:.3f})   "
          f"-> {'SBERT closer' if d_sb < d_eq else 'EQUAL closer (language adds no metric structure)'}")

    def gc(key, field):
        v = np.array([RES[s][key][field] for s in SID if key in RES[s]], float)
        return v[np.isfinite(v)]

    print("\n" + "=" * 100)
    print("  PLAN C — ordinal metrics.  MAE/MACRO/CAL: lower=better.  SKILL: higher=better, 0 = do-nothing")
    print("=" * 100)
    for regime in REGIMES:
        print(f"\n-- regime = {regime} --")
        print(f"{'code':14s}{'rho':>8s}{'MAE':>9s}{'SKILL':>9s}{'MACRO-MAE':>12s}{'CAL-MAE':>10s}")
        rows = ['ALWAYS_MID', 'text', 'ordinal_1d'] + [f'rand{i:02d}' for i in range(NRAND)]
        rmae, rsk, rma, rca = [], [], [], []
        for nm in rows:
            k = f'C|{nm}|{regime}'
            if not any(k in RES[s] for s in SID):
                continue
            vals = {f: gc(k, f) for f in ('rho', 'mae', 'skill', 'macro', 'cal_mae')}
            if nm.startswith('rand'):
                rmae.append(vals['mae'].mean()); rsk.append(vals['skill'].mean())
                rma.append(vals['macro'].mean()); rca.append(vals['cal_mae'].mean())
                continue
            tag = '  <- do-nothing baseline' if nm == 'ALWAYS_MID' else ''
            print(f"{nm:14s}{vals['rho'].mean():>+8.3f}{vals['mae'].mean():>9.3f}"
                  f"{vals['skill'].mean():>+9.3f}{vals['macro'].mean():>12.3f}"
                  f"{vals['cal_mae'].mean():>10.3f}{tag}")
        if rmae:
            print(f"{'rand (mean)':14s}{'':>8s}{np.mean(rmae):>9.3f}{np.mean(rsk):>+9.3f}"
                  f"{np.mean(rma):>12.3f}{np.mean(rca):>10.3f}")
        # does text still beat random once the metric is repaired?
        for f, better in (('mae', 'lower'), ('macro', 'lower'), ('cal_mae', 'lower'), ('skill', 'higher')):
            t = gc(f'C|text|{regime}', f)
            rr = np.mean([gc(f'C|rand{i:02d}|{regime}', f) for i in range(NRAND)], axis=0)
            p = ttest_rel(t, rr).pvalue
            win = (t.mean() < rr.mean()) if better == 'lower' else (t.mean() > rr.mean())
            print(f"    text vs random on {f.upper():9s}: text={t.mean():+.3f} rand={rr.mean():+.3f} "
                  f"p={p:.4f}  -> text {'WINS' if win and p < .05 else ('leads (ns)' if win else 'LOSES')}")

    print("\n" + "=" * 100)
    print("  PLAN E2 — spacing as the ridge target (Pearson is the metric-sensitive one)")
    print("=" * 100)
    print(f"{'regime':13s}{'equal ρ':>10s}{'sbert ρ':>10s}{'p':>9s}   {'equal r':>10s}{'sbert r':>10s}{'p':>9s}")
    for regime in REGIMES:
        se = gc(f'E|equal|{regime}', 'spearman'); ss = gc(f'E|sbert|{regime}', 'spearman')
        pe = gc(f'E|equal|{regime}', 'pearson'); ps = gc(f'E|sbert|{regime}', 'pearson')
        print(f"{regime:13s}{se.mean():>+10.3f}{ss.mean():>+10.3f}{ttest_rel(ss,se).pvalue:>9.4f}   "
              f"{pe.mean():>+10.3f}{ps.mean():>+10.3f}{ttest_rel(ps,pe).pvalue:>9.4f}")

    json.dump(dict(n_subjects=len(SID), sbert_spacing=sb.tolist(), equal=eq.tolist(),
                   empirical=empn.tolist(), sbert_vs_emp_r=float(r_sb), equal_vs_emp_r=float(r_eq),
                   sbert_vs_emp_absdiff=float(d_sb), equal_vs_emp_absdiff=float(d_eq)),
              open(os.path.join(SCR, 't7hj2_metric_and_spacing.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_metric_and_spacing.json")
    print("[read C] If ALWAYS_MID beats text on plain MAE but is pinned at SKILL=0 and a terrible "
          "MACRO-MAE, the repair works. If text then LOSES to random on the repaired metrics, the "
          "'language improves retrieval smoothness' claim is dead on every metric, not just ρ.")
    print("[read E] SBERT spacing helps only if it matches the empirical spacing better than equal "
          "does AND wins on Pearson. Spearman is monotone-invariant so it is nearly blind here — "
          "Pearson is the test.")


if __name__ == '__main__':
    main()
