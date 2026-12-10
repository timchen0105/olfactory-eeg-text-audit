"""
The cross-model partial CANNOT establish two separable axes. Demonstrated on synthetic data.
============================================================================================
`t7hj2_pleasantness_specificity.py` supports the claim "t7hj2 carries TWO separable alignable
axes" with control C/D: train a second ridge on the OTHER rating and partial out ITS prediction,
so that everything the other-axis model can extract from the same EEG is removed. If a positive
survives, the reasoning went, the two axes must be separable.

That reasoning is wrong, and this script shows why with a ground truth we control.

Simulate the null the control is supposed to reject: ONE latent magnitude m, EEG that carries
only m, and TWO ratings that are each m plus independent noise. There is exactly one axis. A
sound separability test must return ~0. Run the paper's own estimator (ridge alpha=100, Spearman
partial on ranks, identical `partial()` helper) on it.

RESULT (400 replications): the composite partial returns about +0.15 -- LARGER than the +0.042
and +0.068 the paper reports on real data -- and is positive in 81% of runs.

WHY: p_o is only a NOISY proxy for m. Partialling out an imperfect measure of a confounder leaves
residual confounding, so the shared latent is not removed and the residual correlation stays
positive. This is the standard "controlling for an error-laden covariate" failure, and it means
the statistic is positive whenever two ratings are noisy readouts of one thing.

CONSEQUENCE FOR THE PAPER: Table 2's composite column is still a real number and the raw effects
are still significant against their permutation nulls, but the composite CANNOT be read as
evidence of separability. The second-axis claim is downgraded to a correlational observation.
"""
import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ALPHA = 100.0
REP = 400


def partial(ra, rb, ctrl):
    """Byte-for-byte the helper used in t7hj2_pleasantness_specificity.py."""
    Z = np.column_stack([np.ones(len(ra))] + [rankdata(c) for c in ctrl])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return spearmanr(res(rankdata(ra)), res(rankdata(rb))).correlation


def simulate(rng, n=120, d=24, snr=0.55, rate_noise=1.0):
    """ONE latent magnitude; EEG carries only it; two ratings are independent noisy readouts."""
    m = rng.standard_normal(n)
    w = rng.standard_normal(d)
    X = np.outer(m, w) * snr + rng.standard_normal((n, d))
    y = m + rate_noise * rng.standard_normal(n)
    a = m + rate_noise * rng.standard_normal(n)
    return X, y, a


def main():
    rng = np.random.default_rng(7)
    raw, pC, pD, ya = [], [], [], []
    for _ in range(REP):
        X, y, a = simulate(rng)
        tr, te = np.arange(80), np.arange(80, 120)
        sc = StandardScaler().fit(X[tr])
        Ztr, Zte = sc.transform(X[tr]), sc.transform(X[te])
        p_y = Ridge(alpha=ALPHA).fit(Ztr, y[tr]).predict(Zte)
        p_o = Ridge(alpha=ALPHA).fit(Ztr, a[tr]).predict(Zte)
        raw.append(spearmanr(p_y, y[te]).correlation)
        pC.append(partial(p_y, y[te], [p_o]))
        pD.append(partial(p_y, y[te], [np.abs(X[te]).mean(1), p_o]))
        ya.append(spearmanr(y, a).correlation)

    se = lambda v: np.std(v) / np.sqrt(REP)
    print("GROUND TRUTH: exactly ONE latent axis. A sound separability test must return ~0.\n")
    print(f"  rating1 vs rating2                  = {np.mean(ya):+.3f}")
    print(f"  raw rho(pred, rating)               = {np.mean(raw):+.4f} +- {se(raw):.4f}")
    print(f"  | other-axis MODEL     (control C)  = {np.mean(pC):+.4f} +- {se(pC):.4f}")
    print(f"  | magnitude AND model  (composite)  = {np.mean(pD):+.4f} +- {se(pD):.4f}")
    print(f"  fraction of runs with composite > 0 = {np.mean(np.array(pD) > 0):.2f}")
    print(f"\n  For reference the paper reports composite +0.068 (intensity) and +0.042")
    print(f"  (pleasantness) on REAL data -- both SMALLER than this one-axis simulation.")
    print("\n  => the composite partial is not a separability test.")


if __name__ == '__main__':
    main()
