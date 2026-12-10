"""
Can PSEUDO-TRIAL AVERAGING rescue the text layer?
=================================================
Averaging k trials of similar rated intensity into a super-trial cuts noise by sqrt(k) and lifted the
numeric readout from rho +0.062 (k=1) to +0.152 (k=6). Two OPPOSITE predictions for the text layer:

  H1 (POWER)        Layer (2) — open-vocabulary readout — failed for a power reason (z~1.75 at n=45,
                    needs ~85 subjects). Averaging is a substitute for more subjects, so it could push
                    the unseen-phrase gallery above its shuffled-gallery control, and could push the
                    discrete argmax retrieval past the line in the strictest regime (now +0.013, ns).
  H2 (DIFFERENTIAL) Text's deficit is shrinkage collapse: the 7 SBERT phrases have adjacent-cos +0.789,
                    so a heavily-shrunk ridge dumps every prediction on the middle rungs. Better SNR
                    means LESS shrinkage, hence less collapse, so averaging might help TEXT more than
                    it helps random codes — the same logic that made k=5 better than k=7.
  NULL PREDICTION   Random codes use the same features and the same rung assignment, so averaging may
                    simply lift both arms equally and leave the text-minus-random gap at ~0.

THREE TRAPS, ALL HANDLED:
  * Pseudo-trial rho is NOT comparable to single-trial rho. Sorting by rating and averaging also
    averages the noise on the TARGET side, which inflates rho by construction. This is a
    signal-quality / dose-response analysis, NOT a better headline. Single-trial stays the headline.
  * Pseudo-trials are formed SEPARATELY inside train and test of every fold (no leakage), and the
    target becomes the group-mean rating.
  * Averaging is done WITHIN intensity level only, NEVER across odorants — averaging by odor would
    destroy the within-odour trial-to-trial signal that is the strong form of the claim. In the
    zero-shot regime the held-out odorant has ~40 trials, so a cell is SKIPPED unless it yields >=6
    test pseudo-trials; otherwise Spearman is computed on too few points to mean anything.

Arms: text ladder / 20 random codes / plain integer / UNSEEN paraphrase gallery / its rung-shuffled
control. Readouts: numeric, text-axis, argmax retrieval, sinkhorn retrieval. Regimes cv / detrend /
zs / zs_detrend. Shuffled-rating nulls throughout.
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
from t7hj2_hubness_and_contrastive import retrieve
from t7hj2_unseen_paraphrase import TEST_LADDERS
from scipy.stats import spearmanr, ttest_rel, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

ALPHA = 100.0
KS = [1, 2, 3, 4, 6]
NRAND = 20
NNULL = 10
MIN_TEST_PSEUDO = 6
REGIMES = ['cv', 'detrend', 'zs', 'zs_detrend']


def pseudo(X, y, k):
    """Sort by rating, average consecutive groups of k. Target = group-mean rating."""
    if k == 1:
        return X, y
    o = np.argsort(y)
    Xs, ys = X[o], y[o]
    n = len(ys) // k
    if n < 3:
        return None, None
    Xp = np.stack([Xs[i * k:(i + 1) * k].mean(0) for i in range(n)])
    yp = np.array([ys[i * k:(i + 1) * k].mean() for i in range(n)])
    return Xp, yp


def run_cell(F, r, od, k, GAL, axis_map, regime):
    """-> {arm: {readout: rho}} for one k, or None."""
    splits = ([(np.isin(od, [q for q in (0, 1, 2) if q != H]) | (od == 3), od == H)
               for H in (0, 1, 2)] if regime.startswith('zs')
              else [(np.isin(np.arange(len(r)), tr), np.isin(np.arange(len(r)), te))
                    for tr, te in KFold(5, shuffle=True, random_state=0).split(F)])
    per_block = {a: {ro: [] for ro in ('numeric', 'axis', 'argmax', 'sinkhorn')} for a in GAL}
    nblk = 0
    for trn, te in splits:
        if trn.sum() < 20 or te.sum() < 8:
            continue
        Xtr, ytr = pseudo(F[trn], r[trn], k)
        Xte, yte = pseudo(F[te], r[te], k)
        if Xtr is None or Xte is None or len(yte) < MIN_TEST_PSEUDO or len(ytr) < 15:
            continue
        b = quantize(ytr)
        sc = StandardScaler().fit(Xtr)
        Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
        pn = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, ytr.astype(float)).predict(Zte)).ravel()
        nblk += 1
        for arm, E in GAL.items():
            if E is None:                                   # plain-integer arm
                p = np.asarray(Ridge(alpha=ALPHA).fit(Ztr, b.astype(float)).predict(Zte)).ravel()
                g = np.clip(np.rint(p), 0, NRUNG - 1)
                per_block[arm]['numeric'].append(spearmanr(pn, yte).correlation)
                per_block[arm]['axis'].append(spearmanr(p, yte).correlation)
                per_block[arm]['argmax'].append(spearmanr(g, yte).correlation)
                per_block[arm]['sinkhorn'].append(spearmanr(g, yte).correlation)
                continue
            P = Ridge(alpha=ALPHA).fit(Ztr, E[b]).predict(Zte)
            ax = axis_map[arm]
            per_block[arm]['numeric'].append(spearmanr(pn, yte).correlation)
            per_block[arm]['axis'].append(spearmanr(P @ ax, yte).correlation)
            per_block[arm]['argmax'].append(spearmanr(retrieve_levels(P, E), yte).correlation)
            sk = retrieve(P, E, 'sinkhorn')
            per_block[arm]['sinkhorn'].append(spearmanr(sk, yte).correlation
                                              if np.std(sk) > 0 else np.nan)
    if nblk < 2:
        return None
    return {a: {ro: float(np.nanmean(v)) if len(v) else np.nan for ro, v in d.items()}
            for a, d in per_block.items()}


def run_subject(p, GAL, axis_map):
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
    rng = np.random.default_rng(6161 + sid)
    out = {}
    for regime in REGIMES:
        Fx, rx = F, r
        if regime.endswith('detrend'):
            Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
            rx = _resid(r, idx)
        for k in KS:
            got = run_cell(Fx, rx, od, k, GAL, axis_map, regime)
            if got is None:
                continue
            for a in got:
                for ro in got[a]:
                    out[f'{a}|{ro}|k{k}|{regime}'] = got[a][ro]
            nl = [run_cell(Fx, rng.permutation(rx), od, k, GAL, axis_map, regime)
                  for _ in range(NNULL)]
            nl = [x for x in nl if x]
            if nl:
                for a in got:
                    for ro in got[a]:
                        out[f'NULL|{a}|{ro}|k{k}|{regime}'] = float(
                            np.nanmean([x[a][ro] for x in nl]))
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    GAL, axis_map = {'text': E, 'ordinal_1d': None}, {}
    axis_map['text'] = (E[-1] - E[0]) / np.linalg.norm(E[-1] - E[0])
    rg = np.random.default_rng(4242)
    for j in range(NRAND):
        Er = rg.standard_normal((NRUNG, 384)); Er /= np.linalg.norm(Er, axis=1, keepdims=True)
        GAL[f'rand{j:02d}'] = Er
        axis_map[f'rand{j:02d}'] = (Er[-1] - Er[0]) / np.linalg.norm(Er[-1] - Er[0])
    Ep = enc.encode(TEST_LADDERS['paraphrase'], normalize_embeddings=True).astype(np.float64)
    GAL['unseen'] = Ep; axis_map['unseen'] = (Ep[-1] - Ep[0]) / np.linalg.norm(Ep[-1] - Ep[0])
    Es = Ep[rg.permutation(NRUNG)]
    GAL['unseen_SHUF'] = Es; axis_map['unseen_SHUF'] = (Es[-1] - Es[0]) / np.linalg.norm(Es[-1] - Es[0])
    print(f"[averaging x text] {len(subs)} subject files | k in {KS} | {NRAND} random codes | "
          f"min {MIN_TEST_PSEUDO} test pseudo-trials/block\n", flush=True)
    print("  ⚠ pseudo-trial rho is NOT comparable to single-trial rho (target noise is averaged too);"
          "\n    this is a dose-response / signal-quality analysis. Single-trial stays the headline.\n",
          flush=True)

    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, GAL, axis_map) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    print(f"\n  usable subjects: {len(SID)}")

    def gc(key):
        v = np.array([RES[s][key] for s in SID if key in RES[s]], float)
        return v[np.isfinite(v)]

    summary = {}
    # ---------- 1. dose-response of the NUMERIC readout (reproduces the known curve) ----------
    print("\n" + "=" * 100)
    print("  1. NUMERIC readout vs k  (sanity: should climb, reproducing the known curve)")
    print("=" * 100)
    print(f"{'regime':13s}" + "".join(f"{'k=' + str(k):>13s}" for k in KS))
    for regime in REGIMES:
        row = f"{regime:13s}"
        for k in KS:
            v = gc(f'text|numeric|k{k}|{regime}')
            row += f"{v.mean():>+13.3f}" if len(v) else f"{'--':>13s}"
        print(row)

    # ---------- 2. H2: does averaging close the text-minus-random gap? ----------
    print("\n" + "=" * 100)
    print("  2. H2 — TEXT vs RANDOM codes (sinkhorn retrieval).  gap = text - random-mean")
    print("=" * 100)
    for regime in REGIMES:
        print(f"\n-- {regime} --")
        print(f"{'k':>4s}{'text':>9s}{'rand mean':>11s}{'rand range':>19s}{'gap':>9s}"
              f"{'p(text vs rand)':>17s}{'text %ile':>11s}")
        for k in KS:
            t = gc(f'text|sinkhorn|k{k}|{regime}')
            if not len(t):
                continue
            per = np.array([gc(f'rand{j:02d}|sinkhorn|k{k}|{regime}').mean() for j in range(NRAND)])
            psub = np.nanmean([gc(f'rand{j:02d}|sinkhorn|k{k}|{regime}') for j in range(NRAND)], axis=0)
            pv = ttest_rel(t, psub).pvalue if len(t) == len(psub) else np.nan
            print(f"{k:>4d}{t.mean():>+9.3f}{per.mean():>+11.3f}"
                  f"{f'[{per.min():+.3f},{per.max():+.3f}]':>19s}{t.mean()-per.mean():>+9.3f}"
                  f"{pv:>17.4f}{100.0*np.mean(per < t.mean()):>10.0f}%")
            summary.setdefault(regime, {}).setdefault(f'k{k}', {})['text_vs_rand'] = dict(
                text=float(t.mean()), rand=float(per.mean()), gap=float(t.mean() - per.mean()),
                p=float(pv))

    # ---------- 3. H1a: discrete retrieval in the strictest regime ----------
    print("\n" + "=" * 100)
    print("  3. H1a — DISCRETE argmax retrieval, strictest regime (zs_detrend): does k push it over?")
    print("=" * 100)
    print(f"{'k':>4s}{'argmax ρ':>11s}{'null':>9s}{'p vs null':>12s}{'p vs 0':>10s}")
    for k in KS:
        v = gc(f'text|argmax|k{k}|zs_detrend'); nl = gc(f'NULL|text|argmax|k{k}|zs_detrend')
        if not len(v):
            continue
        pn = ttest_rel(v, nl).pvalue if len(v) == len(nl) else np.nan
        print(f"{k:>4d}{v.mean():>+11.3f}{nl.mean():>+9.3f}{pn:>12.4f}"
              f"{ttest_1samp(v, 0).pvalue:>10.4f}")
        summary.setdefault('zs_detrend', {}).setdefault(f'k{k}', {})['argmax'] = dict(
            rho=float(v.mean()), null=float(nl.mean()), p_null=float(pn))

    # ---------- 4. H1b: open-vocabulary (unseen gallery) vs its shuffled control ----------
    print("\n" + "=" * 100)
    print("  4. H1b — OPEN-VOCABULARY: unseen paraphrase gallery vs its rung-SHUFFLED control")
    print("=" * 100)
    for regime in ['zs', 'zs_detrend']:
        print(f"\n-- {regime} --")
        print(f"{'k':>4s}{'unseen ρ':>11s}{'SHUF ρ':>10s}{'gap':>9s}{'p(unseen vs SHUF)':>20s}")
        for k in KS:
            u = gc(f'unseen|sinkhorn|k{k}|{regime}'); s = gc(f'unseen_SHUF|sinkhorn|k{k}|{regime}')
            if not len(u) or len(u) != len(s):
                continue
            pv = ttest_rel(u, s).pvalue
            print(f"{k:>4d}{u.mean():>+11.3f}{s.mean():>+10.3f}{u.mean()-s.mean():>+9.3f}{pv:>20.4f}")
            summary.setdefault(regime, {}).setdefault(f'k{k}', {})['open_vocab'] = dict(
                unseen=float(u.mean()), shuf=float(s.mean()), gap=float(u.mean() - s.mean()),
                p=float(pv))

    json.dump(dict(n_subjects=len(SID), ks=KS, nrand=NRAND, summary=summary),
              open(os.path.join(SCR, 't7hj2_averaging_text.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_averaging_text.json")
    print("\n[read] H2 verdict: if the text-minus-random GAP stays ~0 as k rises, averaging lifts both "
          "arms equally and the 'language adds nothing' conclusion is scale-invariant. If the gap turns "
          "positive AND significant, less shrinkage really does let the embedding contribute — that "
          "would be the first genuine language contribution and would then need the full fragility "
          "battery (alpha grid, ladder size, permutation band). H1 verdict: discrete retrieval and "
          "open-vocabulary only count if they beat their OWN controls (null / rung-shuffled gallery), "
          "not merely if the number got bigger — pseudo-trial rho inflates for everything.")


if __name__ == '__main__':
    main()
