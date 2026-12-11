"""
Camera-ready analysis r18 — Table 3, Int-B rows: the Wilcoxon test next to the paired t-test
==========================================================================================
The paper tests across participants with a paired t-test of each participant's real rho against
their own null mean, and states that the Wilcoxon signed-rank test agrees at the .05 level except
where both are reported (Method, Implementation). `fqw2m_multitarget.py` stores only means and
t-test p-values, so its output cannot give the Wilcoxon test.

This script reruns `fqw2m_multitarget.run_subject` unchanged for exp_1 (Int-B1) and exp_2 (Int-B2),
with the 200 matched nulls of the reported runs, in-fold detrending, and the embeddings and random
codes built exactly as in `fqw2m_multitarget.main()`. It keeps every participant's values and
reports both tests for the columns of Table 3 (raw, |magnitude, composite) and for the text-minus-
random-code gap, in every regime and rating dimension. Pairing follows `main()` exactly. The t-test
results must reproduce `fqw2m_multitarget_exp{1,2}.json` exactly, and the script checks that they do.

Nothing in fqw2m_multitarget is modified; it is imported.
"""
import os, sys, json, warnings, numpy as np
warnings.filterwarnings('ignore')
os.environ['NNULL'] = os.environ.get('NNULL', '200')   # read at import, here and in the workers
os.environ['INFOLD'] = '1'                             # the reported runs detrend in-fold (the default)
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from scipy.stats import ttest_rel, wilcoxon
from joblib import Parallel, delayed
from sentence_transformers import SentenceTransformer
import fqw2m_multitarget as FQ
from fqw2m_loader import list_subjects

COLS = (('raw', 'raw', 'p_null'), ('mag', '|magnitude', None), ('all', 'composite', 'p_all'))


def codes():
    """The embeddings and random codes of fqw2m_multitarget.main(), built the same way."""
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E = {d: enc.encode(FQ.LADDERS[d], normalize_embeddings=True).astype(np.float64) for d in FQ.DIMS}
    axes = {d: (E[d][-1] - E[d][0]) / np.linalg.norm(E[d][-1] - E[d][0]) for d in FQ.DIMS}
    rg = np.random.default_rng(5)
    Erand, axrand = [], []
    for _ in range(FQ.NRAND):
        Er = rg.standard_normal((FQ.NRUNG, 384)); Er /= np.linalg.norm(Er, axis=1, keepdims=True)
        Erand.append(Er); axrand.append((Er[-1] - Er[0]) / np.linalg.norm(Er[-1] - Er[0]))
    return E, axes, Erand, axrand


def both(a, b):
    return float(ttest_rel(a, b).pvalue), float(wilcoxon(a - b).pvalue)


def run(exp, E, axes, Erand, axrand):
    subs = list_subjects(exp)
    R = Parallel(n_jobs=16)(delayed(FQ.run_subject)(s, E, axes, Erand, axrand) for s in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    ref = json.load(open(os.path.join(SCR, f'fqw2m_multitarget_exp{exp}.json')))['summary']

    def gc(k):                                   # as in main(): present, then finite
        v = np.array([RES[s][k] for s in SID if k in RES[s]], float)
        return v[np.isfinite(v)]

    name = {1: 'Int-B1', 2: 'Int-B2'}[exp]
    print(f"== exp_{exp} ({name}): {len(subs)} folders, {len(SID)} usable\n")
    print(f"  {'regime':12s}{'rating':14s}{'column':16s}{'rho':>9s}{'t p':>10s}{'Wilcoxon p':>12s}"
          f"   reproduces stored")
    res, opposite, all_match = {}, [], True
    for reg in FQ.REGIMES:
        for d in FQ.DIMS:
            if not len(gc(f'{d}|raw|{reg}')):
                continue
            for key, lab, refk in COLS:
                v, nl = gc(f'{d}|{key}|{reg}'), gc(f'NULL|{d}|{key}|{reg}')
                if len(v) != len(nl) or len(v) < 3:     # main() would fall back to a test against 0
                    print(f"  {reg:12s}{d:14s}{lab:16s}  unpaired in main(); skipped")
                    continue
                pt, pw = both(v, nl)
                mean, st = float(v.mean()), ref[reg][d]
                match = abs(mean - st[{'raw': 'raw', 'mag': 'mag', 'all': 'allctrl'}[key]]) < 1e-12
                if refk is not None:                     # the stored summary keeps no p for |magnitude
                    match &= abs(pt - st[refk]) <= 1e-9 * max(st[refk], 1e-12)
                all_match &= match
                opp = (pt < .05) != (pw < .05)
                if opp:
                    opposite.append(f'{name}|{reg}|{d}|{lab}')
                print(f"  {reg:12s}{d:14s}{lab:16s}{mean:>+9.4f}{pt:>10.4g}{pw:>12.4g}   "
                      f"{'yes' if match else 'NO'}{'' if refk else ' (mean only)'}"
                      f"{'   <-- opposite sides of .05' if opp else ''}", flush=True)
                res[f'{reg}|{d}|{key}'] = dict(rho=mean, p_t=pt, p_wilcoxon=pw, n=len(v),
                                               opposite_sides=bool(opp), reproduces_stored=bool(match),
                                               per_participant=dict(rho=v.tolist(), null_mean=nl.tolist()))
            tx, rn = gc(f'{d}|txt|{reg}'), gc(f'{d}|rnd|{reg}')
            if len(tx) == len(rn) and len(tx) > 2:
                pt, pw = both(tx, rn)
                match = abs(pt - ref[reg][d]['p_gap']) <= 1e-9 * max(ref[reg][d]['p_gap'], 1e-12)
                all_match &= match
                opp = (pt < .05) != (pw < .05)
                if opp:
                    opposite.append(f'{name}|{reg}|{d}|text-minus-random gap')
                print(f"  {reg:12s}{d:14s}{'text - random':16s}{tx.mean() - rn.mean():>+9.4f}{pt:>10.4g}"
                      f"{pw:>12.4g}   {'yes' if match else 'NO'}{'   <-- opposite sides of .05' if opp else ''}",
                      flush=True)
                res[f'{reg}|{d}|gap'] = dict(gap=float(tx.mean() - rn.mean()), p_t=pt, p_wilcoxon=pw,
                                             n=len(tx), opposite_sides=bool(opp), reproduces_stored=bool(match))
    print(f"\n  every t-test result reproduces fqw2m_multitarget_exp{exp}.json: {all_match}")
    print(f"  opposite sides of .05: {opposite if opposite else 'none'}\n", flush=True)
    return dict(n_usable=len(SID), participants=SID, all_reproduce_stored=bool(all_match),
                opposite_sides=opposite, cells=res)


def main():
    E, axes, Erand, axrand = codes()
    print(f"[Rebuttal r18: Table 3 Int-B, paired t and Wilcoxon] {FQ.NNULL} matched nulls | in-fold "
          f"detrending | {FQ.NRAND} random codes\n", flush=True)
    out = {f'exp{e}': run(e, E, axes, Erand, axrand) for e in (1, 2)}
    json.dump(out, open(os.path.join(OUT, 'r18_intb_wilcoxon.json'), 'w'), indent=1)
    print("[saved] rebuttal/r18_intb_wilcoxon.json")


if __name__ == '__main__':
    main()
