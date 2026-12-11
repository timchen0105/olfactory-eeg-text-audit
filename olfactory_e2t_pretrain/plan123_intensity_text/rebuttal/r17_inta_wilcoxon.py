"""
Camera-ready analysis r17 — Table 3, Int-A rows: the Wilcoxon test next to the paired t-test
==========================================================================================
The paper tests across participants with a paired t-test of each participant's real rho against
their own null mean, and states that the Wilcoxon signed-rank test agrees at the .05 level except
where both are reported (Method, Implementation). `t7hj2_table2_clean.py` stores only the mean, the
null mean and the t-test p of each cell, so its output cannot give the Wilcoxon test.

This script reruns `t7hj2_table2_clean.run_subject` unchanged, with the 200 matched nulls of the
reported run and its own per-participant seed (20260728 + participant), keeps every participant's
real value and null mean, and reports both tests for every Int-A cell: intensity and pleasantness,
zs and zs-detrend, raw / |magnitude / |cross-model / composite. The t-test results must reproduce
`t7hj2_table2_clean_WHOLE-EPOCH.json` exactly, and the script checks that they do.

Nothing in t7hj2_table2_clean is modified; it is imported.
"""
import os, sys, glob, json, warnings, numpy as np
warnings.filterwarnings('ignore')
os.environ['NNULL'] = os.environ.get('NNULL', '200')   # read at import, here and in the workers
os.environ.pop('POSTONLY', None)                       # the reported run uses the whole epoch
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from scipy.stats import ttest_rel, wilcoxon
from joblib import Parallel, delayed
import t7hj2_table2_clean as T2
from t7hj2_intensity_text import D

COLS = (('raw', 'raw'), ('pB_mag', '|magnitude'), ('pC_model', '|cross-model'), ('pD_both', 'composite'))


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[Rebuttal r17: Table 3 Int-A, paired t and Wilcoxon] {len(subs)} files | "
          f"{T2.NNULL} matched nulls | whole epoch | in-fold detrending\n", flush=True)
    R = Parallel(n_jobs=16)(delayed(T2.run_subject)(p) for p in subs)
    RES = {s: d for s, d in R if d}; SID = sorted(RES)
    gc = lambda k: np.array([RES[s][k] for s in SID if k in RES[s]], float)
    ref = json.load(open(os.path.join(SCR, 't7hj2_table2_clean_WHOLE-EPOCH.json')))

    print(f"  n = {len(SID)}\n")
    print(f"  {'rating':13s}{'regime':12s}{'column':14s}{'rho':>9s}{'null':>9s}{'t p':>10s}"
          f"{'Wilcoxon p':>12s}   reproduces stored")
    out = dict(nnull=T2.NNULL, participants=SID, cells={})
    opposite, all_match = [], True
    for t in ('intensity', 'pleasantness'):
        for reg in ('zs', 'zs_detrend'):
            for m, lab in COLS:
                v, nl = gc(f'{t}|{m}|{reg}'), gc(f'NULL|{t}|{m}|{reg}')
                keep = np.isfinite(v) & np.isfinite(nl)
                pt = float(ttest_rel(v[keep], nl[keep]).pvalue)
                pw = float(wilcoxon(v[keep] - nl[keep]).pvalue)
                mean, null = float(np.nanmean(v[keep])), float(np.nanmean(nl[keep]))
                st = ref[f'{t}|{reg}'][m]
                match = (abs(mean - st[0]) < 1e-12 and abs(null - st[1]) < 1e-12
                         and abs(pt - st[2]) <= 1e-9 * max(st[2], 1e-12))
                all_match &= match
                opp = (pt < .05) != (pw < .05)
                if opp:
                    opposite.append(f'{t}|{reg}|{lab}')
                print(f"  {t:13s}{reg:12s}{lab:14s}{mean:>+9.4f}{null:>+9.4f}{pt:>10.4g}{pw:>12.4g}   "
                      f"{'yes' if match else 'NO'}{'   <-- opposite sides of .05' if opp else ''}", flush=True)
                out['cells'][f'{t}|{reg}|{m}'] = dict(
                    rho=mean, null=null, p_t=pt, p_wilcoxon=pw, n=int(keep.sum()),
                    n_above=int((v[keep] > nl[keep]).sum()), opposite_sides=bool(opp),
                    reproduces_stored=bool(match), per_participant=dict(rho=v.tolist(), null_mean=nl.tolist()))
    out['all_reproduce_stored'] = bool(all_match)
    out['opposite_sides'] = opposite
    print(f"\n  every t-test result reproduces t7hj2_table2_clean_WHOLE-EPOCH.json: {all_match}")
    print(f"  cells where the two tests fall on opposite sides of .05: {opposite if opposite else 'none'}")
    json.dump(out, open(os.path.join(OUT, 'r17_inta_wilcoxon.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r17_inta_wilcoxon.json")


if __name__ == '__main__':
    main()
