"""
Camera-ready analysis r19 — trial averaging and the text layer: the Wilcoxon test next to the t-test
===================================================================================================
The language section reports that trial averaging lifts the phrase ladder and random codes together
("significant in 2 of 18 averaging cells, uncorrected"). That count comes from paired t-tests in
`t7hj2_averaging_text.py` (Sinkhorn retrieval, text ladder against the mean of 20 random codes, per
participant), whose output stores only means and t-test p-values. The paper states that the Wilcoxon
signed-rank test agrees at the .05 level except where both are reported (Method, Implementation).

This script reruns `t7hj2_averaging_text.run_subject` unchanged (its seeds, its 10 null draws, and the
galleries built exactly as in its `main()`), keeps every participant's values, and reports both
tests for each of the script's three comparisons: text vs random codes (all regimes and k), the
discrete read-out against its null (zs-detrend), and the unseen-paraphrase gallery against its
rung-shuffled control (zs and zs-detrend). The t-test p-values must reproduce
`t7hj2_averaging_text.json` exactly, and the script checks that they do. Like the original, this
analysis uses the earlier (whole-series) detrending convention.

Nothing in t7hj2_averaging_text is modified; it is imported.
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
from sentence_transformers import SentenceTransformer
import t7hj2_averaging_text as AV


def galleries():
    """The galleries and axes of t7hj2_averaging_text.main(), built the same way."""
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E = enc.encode(AV.LADDER, normalize_embeddings=True).astype(np.float64)
    GAL, axis_map = {'text': E, 'ordinal_1d': None}, {}
    axis_map['text'] = (E[-1] - E[0]) / np.linalg.norm(E[-1] - E[0])
    rg = np.random.default_rng(4242)
    for j in range(AV.NRAND):
        Er = rg.standard_normal((AV.NRUNG, 384)); Er /= np.linalg.norm(Er, axis=1, keepdims=True)
        GAL[f'rand{j:02d}'] = Er
        axis_map[f'rand{j:02d}'] = (Er[-1] - Er[0]) / np.linalg.norm(Er[-1] - Er[0])
    Ep = enc.encode(AV.TEST_LADDERS['paraphrase'], normalize_embeddings=True).astype(np.float64)
    GAL['unseen'] = Ep; axis_map['unseen'] = (Ep[-1] - Ep[0]) / np.linalg.norm(Ep[-1] - Ep[0])
    Es = Ep[rg.permutation(AV.NRUNG)]
    GAL['unseen_SHUF'] = Es; axis_map['unseen_SHUF'] = (Es[-1] - Es[0]) / np.linalg.norm(Es[-1] - Es[0])
    return GAL, axis_map


def main():
    subs = sorted(glob.glob(os.path.join(AV.D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    GAL, axis_map = galleries()
    print(f"[Rebuttal r19: averaging x text, paired t and Wilcoxon] {len(subs)} files | k in {AV.KS} | "
          f"{AV.NRAND} random codes | earlier (whole-series) detrending\n", flush=True)
    R = Parallel(n_jobs=16)(delayed(AV.run_subject)(p, GAL, axis_map) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    ref = json.load(open(os.path.join(SCR, 't7hj2_averaging_text.json')))['summary']

    def gc(key):                                 # as in main(): present, then finite
        v = np.array([RES[s][key] for s in SID if key in RES[s]], float)
        return v[np.isfinite(v)]

    out, opposite, all_match = dict(participants=SID, cells={}), [], True

    def report(section, reg, k, a, b, stored_p):
        nonlocal all_match
        pt, pw = float(ttest_rel(a, b).pvalue), float(wilcoxon(a - b).pvalue)
        match = abs(pt - stored_p) <= 1e-9 * max(stored_p, 1e-12)
        all_match &= match
        opp = (pt < .05) != (pw < .05)
        if opp:
            opposite.append(f'{section}|{reg}|k{k}')
        print(f"  {section:26s}{reg:12s}k={k:<3d}n={len(a):<4d}{a.mean() - b.mean():>+9.4f}{pt:>10.4g}"
              f"{pw:>12.4g}   {'yes' if match else 'NO'}{'   <-- opposite sides of .05' if opp else ''}",
              flush=True)
        out['cells'][f'{section}|{reg}|k{k}'] = dict(diff=float(a.mean() - b.mean()), p_t=pt, p_wilcoxon=pw,
                                                     n=len(a), opposite_sides=bool(opp),
                                                     reproduces_stored=bool(match))
        return pt, pw

    print(f"  usable participants: {len(SID)}\n")
    print(f"  {'comparison':26s}{'regime':12s}{'k':6s}{'n':6s}{'diff':>8s}{'t p':>10s}{'Wilcoxon p':>12s}"
          f"   reproduces stored")
    sig_t = sig_w = n_cells = 0
    for reg in AV.REGIMES:                       # text vs random codes: the paper's 18 cells
        for k in AV.KS:
            t = gc(f'text|sinkhorn|k{k}|{reg}')
            if not len(t):
                continue
            psub = np.nanmean([gc(f'rand{j:02d}|sinkhorn|k{k}|{reg}') for j in range(AV.NRAND)], axis=0)
            if len(t) != len(psub):
                continue
            pt, pw = report('text vs random codes', reg, k, t, psub, ref[reg][f'k{k}']['text_vs_rand']['p'])
            n_cells += 1; sig_t += pt < .05; sig_w += pw < .05
    out['text_vs_random_count'] = dict(cells=n_cells, significant_t=int(sig_t), significant_wilcoxon=int(sig_w))
    print(f"\n  text vs random codes: significant (uncorrected) in {sig_t} of {n_cells} cells by the t-test, "
          f"{sig_w} of {n_cells} by the Wilcoxon test\n")
    for k in AV.KS:                              # discrete read-out against its null, strictest regime
        v, nl = gc(f'text|argmax|k{k}|zs_detrend'), gc(f'NULL|text|argmax|k{k}|zs_detrend')
        if len(v) and len(v) == len(nl):
            report('discrete vs null', 'zs_detrend', k, v, nl, ref['zs_detrend'][f'k{k}']['argmax']['p_null'])
    print()
    for reg in ('zs', 'zs_detrend'):             # open vocabulary against its rung-shuffled control
        for k in AV.KS:
            u, s = gc(f'unseen|sinkhorn|k{k}|{reg}'), gc(f'unseen_SHUF|sinkhorn|k{k}|{reg}')
            if len(u) and len(u) == len(s):
                report('unseen vs shuffled', reg, k, u, s, ref[reg][f'k{k}']['open_vocab']['p'])
    out['all_reproduce_stored'] = bool(all_match)
    out['opposite_sides'] = opposite
    print(f"\n  every t-test result reproduces t7hj2_averaging_text.json: {all_match}")
    print(f"  opposite sides of .05: {opposite if opposite else 'none'}")
    json.dump(out, open(os.path.join(OUT, 'r19_averaging_wilcoxon.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r19_averaging_wilcoxon.json")


if __name__ == '__main__':
    main()
