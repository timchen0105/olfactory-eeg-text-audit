"""
Two follow-ups to the t7hj2 time-frequency sweep.
=================================================
PART A -- MATCHED-DURATION 1 s WINDOW PROFILE (makes the pre-stimulus control airtight).
  In the sweep, 'pre' was 1 s but 'post' was 3.85 s, so pre's band-power estimate had ~4x less data
  and was necessarily noisier. "pre is weaker" could therefore be a WINDOW-LENGTH artifact rather
  than "there is no pre-stimulus signal". Here every window is exactly 1.000 s (512 samples,
  nperseg=256 -> identical estimation quality), tiling the epoch:
      pre[-1,0]  p1[0,1]  p2[.95,1.95]  p3[1.9,2.9]  p4[2.85,3.85]
  This simultaneously delivers a proper TIME COURSE of where in the post-stimulus period the
  intensity signal lives -- the direct, matched-quality answer to "keep the time course".
  Key test: each post window PAIRED against pre (same subjects, same estimation quality).

PART B -- IS post_T2's TEXT-METRIC LEAD REAL? In the sweep, splitting the post-stimulus period into
  2 segments beat whole-trial on the TEXT retrieval metric in all 4 regimes, and in the strictest
  regime (zs_detrend) whole was ns (+0.013, p=.62) while post_T2 was +0.077 (p<.0001). That lead
  emerged from a 12-variant x 4-regime x 2-metric sweep, so it is exactly the kind of thing that
  can be a multiple-comparison artifact. Here it gets a proper paired test: paired t + Wilcoxon +
  bootstrap CI on the per-subject difference, with Bonferroni over the 11 non-baseline variants
  of the sweep (threshold p < .05/11 = .0045).

Writes t7hj2_matched_window_profile.{json,png}. CPU-parallel; OMP_NUM_THREADS=1.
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
from t7hj2_timefreq_features import load_tv, _bp, build, eval_cell, CODEMAP, REGIMES, D
from t7hj2_intensity_text import LADDER
from scipy.stats import ttest_rel, ttest_1samp, wilcoxon
from joblib import Parallel, delayed
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NNULL = 20
WIN = 1.000                                                    # every window exactly 1 s
STARTS = [-1.0, 0.0, 0.95, 1.90, 2.85]                         # pre + 4 post tiling 0..3.85
WLAB = ['pre[-1,0]', 'p1[0,1]', 'p2[.95,1.95]', 'p3[1.9,2.9]', 'p4[2.85,3.85]']
NBON = 11                                                      # non-baseline variants in the sweep


def bp_win(x, fs, tvec, t0):
    i = np.where((tvec >= t0) & (tvec < t0 + WIN))[0]
    return _bp(x[:, i], fs), len(i)


def run_subject(p, E_text, seed=0):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    r = ti[:, 2].astype(float); idx = ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    base_ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0)
    if base_ok.sum() < 40 or len(set(od[base_ok & (od < 3)])) < 3:
        return sid, None, None
    # ---- Part A: matched 1 s windows
    A, nsamp = {}, None
    for t0, lab in zip(STARTS, WLAB):
        F = np.stack([bp_win(x, fs, tvec, t0)[0] for x in trials])
        nsamp = bp_win(trials[0], fs, tvec, t0)[1]
        ok = base_ok & np.isfinite(F).all(1)
        if ok.sum() < 40:
            continue
        o = np.argsort(idx[ok])
        A[lab] = {reg: eval_cell(F[ok][o], r[ok][o], od[ok][o], idx[ok][o], reg, E_text, seed + 7 * sid)
                  for reg in REGIMES}
        A[lab]['nsamp'] = int(nsamp)
    # ---- Part B: whole vs post_T2
    B = {}
    for mode in ('whole', 'post_T2'):
        F = build(trials, fs, tvec, mode)
        ok = base_ok & np.isfinite(F).all(1)
        o = np.argsort(idx[ok])
        B[mode] = {reg: eval_cell(F[ok][o], r[ok][o], od[ok][o], idx[ok][o], reg, E_text, seed + 7 * sid)
                   for reg in REGIMES}
    return sid, A, B


def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    return tuple(np.percentile(d[rng.integers(0, len(d), (n, len(d)))].mean(1), [2.5, 97.5]))


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_text = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, E_text) for p in subs)
    R = [(s, a, b) for s, a, b in R if a]
    SID = [s for s, _, _ in R]; AA = {s: a for s, a, _ in R}; BB = {s: b for s, _, b in R}
    print(f"\n[t7hj2 matched-window profile] {len(SID)} subjects | every window exactly "
          f"{WIN:.3f} s = {AA[SID[0]][WLAB[0]]['nsamp']} samples, nperseg=256 (identical estimation quality)\n")

    def cA(lab, reg, key): return np.array([AA[s][lab][reg][key] for s in SID], float)
    def cB(mode, reg, key): return np.array([BB[s][mode][reg][key] for s in SID], float)

    out = {'part_a': {}, 'part_b': {}}
    print("=" * 100)
    print("  PART A -- MATCHED 1 s WINDOWS (each post window PAIRED vs the pre window)")
    print("=" * 100)
    for reg in REGIMES:
        wk = 'num_w' if reg.startswith('zs') else 'num'
        pre = cA(WLAB[0], reg, wk)
        print(f"\n-- regime = {reg}{'  (within-held-odorant)' if reg.startswith('zs') else ''} --")
        print(f"{'window':16s}{'numRho':>9s}{'n>0':>7s}{'null':>8s}{'p vs null':>11s}{'p vs 0':>9s}"
              f"{'p vs PRE':>10s}{'txtRho':>9s}")
        for lab in WLAB:
            v = cA(lab, reg, wk); nl = cA(lab, reg, wk + '_null')
            t = cA(lab, reg, 'txt_w' if reg.startswith('zs') else 'txt')
            pp = ttest_rel(v, pre).pvalue if lab != WLAB[0] else np.nan
            star = ''
            if lab != WLAB[0] and pp < 0.05 / 4: star = ' *'          # Bonferroni over 4 post windows
            print(f"{lab:16s}{v.mean():>+9.3f}{int((v>0).sum()):>4d}/{len(v):<2d}{nl.mean():>+8.3f}"
                  f"{ttest_rel(v,nl).pvalue:>11.4f}{ttest_1samp(v,0).pvalue:>9.4f}"
                  f"{(f'{pp:.4f}' if np.isfinite(pp) else '-'):>10s}{t.mean():>+9.3f}{star}")
            out['part_a'].setdefault(reg, {})[lab] = dict(
                num=float(v.mean()), null=float(nl.mean()), p_null=float(ttest_rel(v, nl).pvalue),
                p_zero=float(ttest_1samp(v, 0).pvalue),
                p_vs_pre=(float(pp) if np.isfinite(pp) else None), txt=float(t.mean()))

    print("\n" + "=" * 100)
    print(f"  PART B -- whole vs post_T2, paired.  Bonferroni over {NBON} sweep variants -> p < {0.05/NBON:.4f}")
    print("=" * 100)
    print(f"{'regime':13s}{'metric':7s}{'whole':>8s}{'post_T2':>9s}{'diff':>8s}{'95% CI':>18s}"
          f"{'paired t p':>12s}{'wilcox p':>10s}{'survives Bonf':>15s}")
    for reg in REGIMES:
        for met, key in (('num', 'num_w' if reg.startswith('zs') else 'num'),
                         ('text', 'txt_w' if reg.startswith('zs') else 'txt')):
            w = cB('whole', reg, key); t2 = cB('post_T2', reg, key)
            d = t2 - w; lo, hi = boot_ci(d)
            pt = ttest_rel(t2, w).pvalue; pw = wilcoxon(t2, w).pvalue
            surv = 'YES' if pt < 0.05 / NBON else ('no (p<.05 only)' if pt < 0.05 else 'no')
            print(f"{reg:13s}{met:7s}{w.mean():>+8.3f}{t2.mean():>+9.3f}{d.mean():>+8.3f}"
                  f"{f'[{lo:+.3f},{hi:+.3f}]':>18s}{pt:>12.4f}{pw:>10.4f}{surv:>15s}")
            out['part_b'].setdefault(reg, {})[met] = dict(
                whole=float(w.mean()), post_T2=float(t2.mean()), diff=float(d.mean()),
                ci=[float(lo), float(hi)], p_paired=float(pt), p_wilcoxon=float(pw),
                survives_bonferroni=bool(pt < 0.05 / NBON))

    # ---------------- figure ----------------
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    xs = np.arange(len(WLAB))
    for reg, c in zip(REGIMES, ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']):
        wk = 'num_w' if reg.startswith('zs') else 'num'
        m = [cA(l, reg, wk).mean() for l in WLAB]
        se = [cA(l, reg, wk).std(ddof=1) / np.sqrt(len(SID)) for l in WLAB]
        ax[0].errorbar(xs, m, yerr=se, marker='o', capsize=3, label=reg, color=c)
    ax[0].axhline(0, color='k', lw=.8)
    ax[0].axvspan(-.4, .4, color='red', alpha=.10)
    ax[0].text(0, ax[0].get_ylim()[1] * .93, 'PRE-stimulus\n(must be null)', ha='center', fontsize=8, color='darkred')
    ax[0].set_xticks(xs); ax[0].set_xticklabels(WLAB, fontsize=8, rotation=15)
    ax[0].set_ylabel('numeric Spearman ρ (mean ± SEM)')
    ax[0].set_title('A. Matched 1 s windows: where in time is the intensity signal?\n'
                    '(identical estimation quality in every window)', fontsize=10)
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.25)

    w = .35; xr = np.arange(len(REGIMES))
    for j, mode in enumerate(('whole', 'post_T2')):
        vals, errs = [], []
        for reg in REGIMES:
            k = 'txt_w' if reg.startswith('zs') else 'txt'
            v = cB(mode, reg, k); vals.append(v.mean()); errs.append(v.std(ddof=1) / np.sqrt(len(SID)))
        ax[1].bar(xr + (j - .5) * w, vals, w, yerr=errs, capsize=3,
                  label=f"{mode} ({24 if mode=='whole' else 48}d)", alpha=.85)
    ax[1].axhline(0, color='k', lw=.8)
    ax[1].set_xticks(xr); ax[1].set_xticklabels(REGIMES, fontsize=9)
    ax[1].set_ylabel('TEXT-retrieval Spearman ρ (mean ± SEM)')
    ax[1].set_title('B. Does splitting post-stimulus into 2 segments help\nthe text metric?', fontsize=10)
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.25, axis='y')
    plt.tight_layout()
    fig.savefig(os.path.join(SCR, 't7hj2_matched_window_profile.png'), dpi=150)
    json.dump(dict(n_subjects=len(SID), window_s=WIN, starts=STARTS, nnull=NNULL,
                   bonferroni_nvar=NBON, **out),
              open(os.path.join(SCR, 't7hj2_matched_window_profile.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_matched_window_profile.json / .png")
    print("[read A] Post windows significantly > PRE at matched estimation quality => the effect is a "
          "genuine post-stimulus response, NOT a window-length artifact and NOT slow drift. Which post "
          "window is largest = the time course, obtained without any unmatched comparison.")
    print("[read B] post_T2 counts as a real improvement ONLY if it clears Bonferroni AND does so in the "
          "zero-shot regimes, not just cv. Otherwise it is a sweep artifact and 'whole' stays the feature.")


if __name__ == '__main__':
    main()
