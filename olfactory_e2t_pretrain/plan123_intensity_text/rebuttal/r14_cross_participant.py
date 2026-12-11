"""
Camera-ready analysis r14 — cross-participant transfer, rerun with 200 matched nulls
==================================================================================
The paper's Limitations report a cross-participant test on Int-A. The submitted version's numbers
came from `t7hj2_cross_subject.py` run with its default of 20 matched nulls
(`run_logs/cross_subject.log` and `t7hj2_cross_subject.json`: new participant p = .047). The main
tables use 200 draws, and at 20 draws the null mean is noisy enough to move a borderline p across
.05 between seeds (README, Determinism). This script reruns the same test with 200 draws:

  new participant                  rho = -0.029, paired t p = .067, Wilcoxon p = .034
                                   (15 of 45 above their own null)
  new participant and new odorant  rho = -0.053, paired t p = 3e-4, Wilcoxon p = 4e-4
                                   (12 of 45 above): below its null

For a new participant the two tests fall on opposite sides of .05, so the paper reports both, as
its Implementation section requires.

Nothing in t7hj2_cross_subject is modified. Its estimator (`prep`, `score_within`, `score_loso`)
is imported, and its `main()` is replayed with the same seed (3141) and the same order of random
draws, so `NNULL=200 python t7hj2_cross_subject.py` prints the same three result lines. This script
also keeps each participant's value and null mean, and adds a Wilcoxon signed-rank test next to
the paired t-test.

Detrending. `prep` fits each participant's quadratic acquisition trend to that participant's whole
series, training and test trials together, before any split. That is the earlier detrending
convention, and the paper labels this analysis with it. The docstring of t7hj2_cross_subject.py
says the trend is "fitted within each participant on their training trials only"; that sentence
does not describe `prep`.
"""
import os, sys, glob, json, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from scipy.stats import ttest_rel, wilcoxon
from joblib import Parallel, delayed
import t7hj2_cross_subject as CS
from t7hj2_intensity_text import D

NNULL = int(os.environ.get('NNULL', '200'))
LABEL = {'loso': 'new participant', 'loso_zeroshot': 'new participant and new odorant'}


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    S = [x for x in Parallel(n_jobs=16)(delayed(CS.prep)(p) for p in subs) if x]
    print(f"[Rebuttal r14: cross-participant] Int-A | {len(S)} participants | {NNULL} matched nulls | "
          f"earlier (whole-series) detrending\n", flush=True)

    rng = np.random.default_rng(3141)            # the seed of t7hj2_cross_subject.main()
    out = dict(nnull=NNULL, participants=[int(d['sid']) for d in S])

    # within-participant reference: same draws, in the same order, as t7hj2_cross_subject.main()
    real_w = float(CS.score_within(S))
    null_w = float(np.mean([CS.score_within(S, {d['sid']: rng.permutation(d['y']) for d in S})
                            for _ in range(NNULL)]))
    print(f"  within participant (reference)    rho = {real_w:+.4f}   null = {null_w:+.4f}")
    out['within'] = dict(rho=real_w, null=null_w)

    for name, zsflag in (('loso', False), ('loso_zeroshot', True)):
        per = CS.score_loso(S, zsflag)
        v = np.array([per[d['sid']] for d in S], float)
        nulls = []
        for _ in range(NNULL):
            ov = {d['sid']: rng.permutation(d['y']) for d in S}
            pn = CS.score_loso(S, zsflag, ov)
            nulls.append(np.array([pn[d['sid']] for d in S], float))
        nl = np.nanmean(np.vstack(nulls), axis=0)
        m = np.isfinite(v) & np.isfinite(nl)
        p = float(ttest_rel(v[m], nl[m]).pvalue) if m.sum() > 2 else np.nan
        pw = float(wilcoxon(v[m] - nl[m]).pvalue) if m.sum() > 2 else np.nan
        n_above = int((v[m] > nl[m]).sum())
        print(f"  {LABEL[name]:33s} rho = {np.nanmean(v[m]):+.4f}   null = {np.nanmean(nl[m]):+.4f}   "
              f"paired t p = {p:.4f}   Wilcoxon p = {pw:.4f}   ({int(m.sum())} participants, "
              f"{n_above} above their own null)", flush=True)
        out[name] = dict(rho=float(np.nanmean(v[m])), null=float(np.nanmean(nl[m])), p=p,
                         p_wilcoxon=pw, n=int(m.sum()), n_above=n_above,
                         per_participant=dict(rho=v.tolist(), null_mean=nl.tolist()))

    json.dump(out, open(os.path.join(OUT, 'r14_cross_participant.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r14_cross_participant.json")


if __name__ == '__main__':
    main()
