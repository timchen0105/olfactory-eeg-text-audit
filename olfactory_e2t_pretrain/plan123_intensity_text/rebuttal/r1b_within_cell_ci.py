"""
Camera-ready analysis A2 -- how much of the within-cell composite's drop is noise?
==============================================================================
Reads the per-participant values of r1_concentration.json (zs_detrend, n = 45) and adds what r1 did not print: a bootstrap 95% CI for
wc_comp, and paired comparisons of wc_comp with the other concentration controls.
"""
import os, json, numpy as np
from scipy.stats import ttest_rel, wilcoxon
OUT = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(OUT, 'r1_concentration.json')))['per_subject']
SID = sorted(P, key=int)
g = lambda k: np.array([P[s][f'{k}|zs_detrend'] for s in SID], float)
rng = np.random.default_rng(1)


def boot(v):
    return np.percentile([rng.choice(v, len(v)).mean() for _ in range(10000)], [2.5, 97.5])


wc = g('wc_comp'); lo, hi = boot(wc)
print(f"wc_comp {wc.mean():+.4f}, SE {wc.std(ddof=1) / np.sqrt(len(wc)):.4f}, 95% CI [{lo:+.3f}, {hi:+.3f}], n>0 {(wc > 0).sum()}/{len(wc)}")
for k in ('pF_all', 'tr_pF', 'pD_both', 'wc_raw'):
    o = g(k); d = wc - o; lo, hi = boot(d)
    print(f"wc_comp - {k:8s} ({o.mean():+.4f}): {d.mean():+.4f}, 95% CI [{lo:+.3f}, {hi:+.3f}], paired t {ttest_rel(wc, o).pvalue:.4f}, Wilcoxon {wilcoxon(d).pvalue:.4f}")
