"""
Camera-ready analysis r13 — participants needed to detect a language benefit
===========================================================================
Replaces the "about 115 participants" figure of the submitted paper, whose cited script
(`t7hj2_close_two_gaps.py`) does not print it.

Input: the per-participant text-minus-random gap of the axis read-out in the strictest regime
(zs_detrend, in-fold), from `r2_random_axis_infold.json` (45 participants). The largest benefit the
data still permit is the upper end of the gap's 95% CI (+0.012). A paired (one-sample) t-test on the
gap, two-sided alpha = .05, needs n participants for 80% power; n is found with the noncentral t
distribution and, for comparison, with the normal approximation n = ((z_.975 + z_.80) * sd / delta)^2.
"""
import os, json, numpy as np
from scipy.stats import nct, t as tdist, norm

OUT = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(OUT, 'r2_random_axis_infold.json')))['summary']['AXIS|zs_detrend']
sd, gap, ci = S['gap_sd'], S['gap_text_minus_rand'], S['gap_ci95']
ALPHA, POWER = 0.05, 0.80


def power(n, delta):
    df = n - 1
    tc = tdist.ppf(1 - ALPHA / 2, df)
    ncp = delta / sd * np.sqrt(n)
    return (1 - nct.cdf(tc, df, ncp)) + nct.cdf(-tc, df, ncp)


print(f"[r13: power] zs_detrend axis read-out, text - random gap over {S['n']} participants: "
      f"mean {gap:+.4f}, 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}], sd {sd:.4f}")
res = {}
for delta in (round(ci[1], 3), 0.013):
    n = 3
    while power(n, delta) < POWER:
        n += 1
    n_norm = ((norm.ppf(1 - ALPHA / 2) + norm.ppf(POWER)) * sd / delta) ** 2
    res[f'{delta:.3f}'] = dict(n_t=int(n), n_normal=float(n_norm))
    print(f"  delta = {delta:.3f}: n = {n} participants (noncentral t, 80% power, two-sided .05); "
          f"normal approximation {n_norm:.1f}")
json.dump(dict(sd=sd, gap=gap, ci95=ci, n_input=S['n'], required=res),
          open(os.path.join(OUT, 'r13_power.json'), 'w'), indent=1)
print("[saved] rebuttal/r13_power.json")
