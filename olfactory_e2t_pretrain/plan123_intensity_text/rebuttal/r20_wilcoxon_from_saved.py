"""
Camera-ready analysis r20 — the Wilcoxon test from saved per-participant values
==============================================================================
The paper tests across participants with a paired t-test of each participant's real rho against
their own null mean, and states that the Wilcoxon signed-rank test agrees at the .05 level except
where both are reported (Method, Implementation). Several rebuttal scripts saved every participant's
values but ran only the t-test, or ran the Wilcoxon test for only one of their two nulls:

  r2   Table 6, text vs random codes vs integer        (imports wilcoxon but never calls it)
  r3   Table 7, temporal-resolution variants
  r6   rating-prompt timing, ordinary matched null    (r6 ran Wilcoxon for the within-cell null only)
  r7   middle five rungs
  r9   Table 5, band and ROI subsets; weight agreement within vs between people
                                                      (imports wilcoxon but never calls it)
  r9b  Table 5, shared vs person-specific sign
  r11  high- vs low-concentration difference

This script rebuilds each comparison from the shipped JSON with the same pairing as the script that
wrote it, recomputes the t-test (it must equal the stored p wherever one is stored), and adds the
Wilcoxon test. Nothing is refitted; it reads JSON only and takes seconds. Table 3 and the trial-
averaging comparison did not save per-participant values; r17, r18 and r19 rerun them.
"""
import os, json, numpy as np
from scipy.stats import ttest_rel, wilcoxon, spearmanr

OUT = os.path.dirname(os.path.abspath(__file__))
load = lambda name: json.load(open(os.path.join(OUT, name)))
RESULTS, OPPOSITE, MISMATCH = {}, [], []


def check(src, name, a, b, stored=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pt, pw = float(ttest_rel(a, b).pvalue), float(wilcoxon(a - b).pvalue)
    match = None if stored is None else bool(abs(pt - stored) <= 1e-9 * max(stored, 1e-12))
    opp = (pt < .05) != (pw < .05)
    if opp:
        OPPOSITE.append(f'{src}: {name}')
    if match is False:
        MISMATCH.append(f'{src}: {name}')
    print(f"  {name:48s} n={len(a):2d}  t p={pt:<10.4g} Wilcoxon p={pw:<10.4g}"
          f"{'' if match is None else ('  [t = stored]' if match else '  [t != STORED]')}"
          f"{'   <-- opposite sides of .05' if opp else ''}")
    RESULTS.setdefault(src, []).append(dict(comparison=name, n=len(a), p_t=pt, p_wilcoxon=pw,
                                            stored_p_t=stored, reproduces_stored=match, opposite_sides=opp))


def r2():
    d = load('r2_random_axis_infold.json'); ps = d['per_subject']; SID = sorted(ps, key=int)
    col = lambda name, reg, i: np.array([ps[s][f'{name}|{reg}'][i] for s in SID], float)
    for mi, label in ((0, 'AXIS'), (1, 'RETRIEVAL')):
        for reg in ('cv', 'detrend', 'zs', 'zs_detrend'):
            t, tn = col('text', reg, mi), col('text', reg, mi + 2)
            o1, o1n = col('ordinal_1d', reg, mi), col('ordinal_1d', reg, mi + 2)
            rs = np.nanmean([col(f'rand{i:02d}', reg, mi) for i in range(20)], axis=0)
            k = np.isfinite(t) & np.isfinite(tn) & np.isfinite(rs) & np.isfinite(o1) & np.isfinite(o1n)
            s = d['summary'][f'{label}|{reg}']
            check('r2', f'{label} {reg}: text vs null', t[k], tn[k], s['p_text_null'])
            check('r2', f'{label} {reg}: integer vs null', o1[k], o1n[k], s['p_integer_null'])
            check('r2', f'{label} {reg}: text vs random codes', t[k], rs[k], s['p_text_vs_rand'])
            check('r2', f'{label} {reg}: text vs integer', t[k], o1[k], s['p_text_vs_integer'])


def r3():
    d = load('r3_timefreq_infold.json'); ps = d['per_subject']; SID = sorted(ps, key=int); S = d['summary']
    get = lambda m, i: np.array([ps[s][m]['real'][i] for s in SID if m in ps[s]], float)
    ai = d['alphas'].index(100.0)
    w = get('whole', ai)
    for m in S:
        v = get(m, ai); nl = np.array([ps[s][m]['null100'] for s in SID if m in ps[s]], float)
        k = np.isfinite(v) & np.isfinite(nl)
        check('r3', f'{m} vs null (alpha 100)', v[k], nl[k], S[m]['p_null'])
        if m != 'whole':
            check('r3', f'{m} vs whole trial (alpha 100)', v, w, S[m]['p_vs_whole'])
    means = {m: [np.nanmean(get(m, i)) for i in range(len(d['alphas']))] for m in S}
    wi = int(np.nanargmax(means['whole']))
    for m in S:
        if m != 'whole':
            bi = int(np.nanargmax(means[m]))
            check('r3', f'{m} vs whole, each at its best alpha', get(m, bi), get('whole', wi),
                  S[m]['p_best_vs_whole_best'])


def r6():
    d = load('r6_window.json'); ps = d['per_subject']; SID = sorted(ps, key=int); S = d['summary']
    gc = lambda k: np.array([ps[s].get(k, np.nan) for s in SID], float)
    for w in S:
        for key in S[w]:
            v, nx, nw = gc(f'{w}|{key}'), gc(f'{w}|NULLx|{key}'), gc(f'{w}|NULLw|{key}')
            k = np.isfinite(v) & np.isfinite(nx) & np.isfinite(nw)
            check('r6', f'{w} {key} vs ordinary matched null', v[k], nx[k], S[w][key]['p_x'])


def r7():
    d = load('r7_rungs.json'); ps = d['per_subject']; SID = sorted(ps, key=int)
    g = lambda part, key: np.array([ps[s][part][key] for s in SID], float)
    for key in ('numeric', 'text'):
        mv, nm = g('mid', key), g('null_mid', key); k = np.isfinite(mv) & np.isfinite(nm)
        check('r7', f'middle rungs, {key} vs null', mv[k], nm[k], d['summary'][key]['p_mid_vs_null'])
    rs = np.nanmean([g('mid', f'rand{i:02d}') for i in range(20)], 0)
    check('r7', 'middle rungs, text vs random codes', g('mid', 'text'), rs)
    check('r7', 'middle rungs, text vs integer', g('mid', 'text'), g('mid', 'integer'))


def r9():
    d = load('r9_roi_band.json'); ps = d['per_subject']; SID = sorted(ps, key=int)
    g = lambda key: np.array([ps[s][key] for s in SID], float)
    full = g('full')
    for name, s in d['summary'].items():
        if name == 'weights':
            continue
        v, nl = g(name), g(f'NULL|{name}'); k = np.isfinite(v) & np.isfinite(nl)
        check('r9', f'{name} vs null', v[k], nl[k], s['p_null'])
        if name != 'full':
            check('r9', f'{name} vs full model', v[k], full[k], s['p_vs_full'])
    Wo = np.array([ps[s]['w_odd'] for s in SID]); We = np.array([ps[s]['w_even'] for s in SID])
    within = np.array([spearmanr(a, b).correlation for a, b in zip(Wo, We)])
    between = np.array([np.nanmean([spearmanr(Wo[i], We[j]).correlation for j in range(len(Wo)) if j != i])
                        for i in range(len(Wo))])
    check('r9', 'weight agreement, within vs between people', within, between)


def r9b():
    d = load('r9b_sign.json'); ps = d['per_subject']; SID = sorted(ps, key=int)
    g = lambda key: np.array([ps[s][key] for s in SID], float)
    for band, s in d['summary'].items():
        for v in ('fixed', 'ownsign'):
            key = f'{v}|avg|{band}'; x, nl = g(key), g('NULL|' + key); k = np.isfinite(x) & np.isfinite(nl)
            check('r9b', f'{band} {v}', x[k], nl[k], s[v]['p'])
            key = f'{v}|OBminusPC|{band}'; x, nl = g(key), g('NULL|' + key); k = np.isfinite(x) & np.isfinite(nl)
            check('r9b', f'{band} {v}, bulb minus piriform', x[k], nl[k], s[f'{v}_OBminusPC']['p'])


def r11():
    d = load('r11_conc_stratified.json'); ps = d['per_subject']; SID = sorted(ps, key=int)
    gc = lambda key: np.array([ps[s].get(key, np.nan) for s in SID], float)
    for base in ('wc_raw', 'wc_comp'):
        lo = gc(f'{base}_low') - gc(f'NULLw|{base}_low'); hi = gc(f'{base}_high') - gc(f'NULLw|{base}_high')
        k = np.isfinite(lo) & np.isfinite(hi)
        check('r11', f'{base}, high vs low concentration', hi[k], lo[k],
              d['summary'][f'{base}_high_minus_low']['p_t'])


def main():
    print("[Rebuttal r20: Wilcoxon from saved per-participant values] r2, r3, r6, r7, r9, r9b, r11\n")
    for f in (r2, r3, r6, r7, r9, r9b, r11):
        print(f"== {f.__name__}")
        f()
        print()
    n = sum(len(v) for v in RESULTS.values())
    print(f"  {n} comparisons; t-test differs from a stored value in: {MISMATCH if MISMATCH else 'none'}")
    print(f"  opposite sides of .05: {OPPOSITE if OPPOSITE else 'none'}")
    json.dump(dict(results=RESULTS, opposite_sides=OPPOSITE, t_mismatch=MISMATCH),
              open(os.path.join(OUT, 'r20_wilcoxon_from_saved.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r20_wilcoxon_from_saved.json")


if __name__ == '__main__':
    main()
