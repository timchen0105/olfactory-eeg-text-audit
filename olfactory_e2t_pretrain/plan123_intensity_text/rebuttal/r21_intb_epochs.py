"""
Camera-ready analysis r21 — the Int-B epochs, and the replication on post-stimulus samples only
================================================================================================
Method ("Features") gives each experiment's released epoch. Results (the Int-B replication
paragraph) and Limitations report what happens to the Int-B composite when the features use
post-stimulus samples only. This script produces every number in those sentences.

  1. The released epochs, read from every trial's own time axis in every folder. Int-B2: -1.2 to
     +1.3 s on every trial, so about half of each epoch is pre-stimulus. Int-B1: from about -1.3 s
     to a trial-dependent end (median 6.4 s).
  2. `fqw2m_multitarget.run_subject`, unchanged, with the 200 matched nulls and in-fold
     detrending of the reported runs, on features from
       * the whole released epoch: must reproduce `fqw2m_multitarget_exp{1,2}.json` exactly;
       * the post-stimulus window, 0 <= t < 1.3 s, in both experiments (in Int-B2 this is every
         post-stimulus sample);
       * the pre-stimulus window, -1.2 <= t < 0 s, in Int-B2.
     Group tests follow `main()`: a paired t-test of each participant's rho against their own
     null mean; the Wilcoxon signed-rank test is printed beside it.
  3. Whole epoch against post-stimulus only, paired within the same participants.
  4. Int-B1 only: whether the trial-dependent epoch length tracks the ratings, within participant
     and within odorant. A longer epoch may include the rating period, whose onset is not recorded.

Nothing in fqw2m_multitarget is modified; it is imported. The window reaches `fqw2m_loader` through
WIN_LO / WIN_HI, which cut every trial by its own time axis.
"""
import os, sys, json, warnings, numpy as np
warnings.filterwarnings('ignore')
os.environ['NNULL'] = os.environ.get('NNULL', '200')   # read at import, here and in the workers
os.environ['INFOLD'] = '1'                             # the reported runs detrend in-fold (the default)
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
for v in ('WIN_LO', 'WIN_HI', 'POSTONLY'):            # the whole-epoch runs must see no window
    os.environ.pop(v, None)
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
import h5py
from scipy.stats import ttest_rel, ttest_1samp, wilcoxon, spearmanr
from joblib import Parallel, delayed
from sentence_transformers import SentenceTransformer
import fqw2m_multitarget as FQ
from fqw2m_loader import list_subjects, load_subject

NAME = {1: 'Int-B1', 2: 'Int-B2'}
POST, PRE = (0.0, 1.3), (-1.2, 0.0)
RUNS = [(2, 'whole', None), (2, 'post', POST), (2, 'pre', PRE), (1, 'whole', None), (1, 'post', POST)]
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


# --- 1. the released epochs ------------------------------------------------------------------
def epochs(exp):
    t0, t1, ns = [], [], []
    for sd in list_subjects(exp):
        with h5py.File(os.path.join(sd, 'source_data.mat'), 'r') as f:
            for r in np.asarray(f['source_data_ROI']['time']).ravel():
                t = np.array(f[r]).ravel()
                t0.append(t[0]); t1.append(t[-1]); ns.append(t.size)
    t0, t1 = np.array(t0), np.array(t1)
    pre = -t0 / (t1 - t0)
    q = lambda v: {k: float(np.percentile(v, k)) for k in (0, 5, 25, 50, 75, 95, 100)}
    out = dict(n_folders=len(list_subjects(exp)), n_trials=int(t0.size), start=q(t0), end=q(t1),
               samples=sorted(set(int(n) for n in ns)) if len(set(ns)) <= 3 else 'vary',
               pre_stimulus_share_median=float(np.median(pre)))
    print(f"  {NAME[exp]}: {out['n_folders']} folders, {out['n_trials']} trials | start "
          f"{t0.min():+.3f} to {t0.max():+.3f} s (median {np.median(t0):+.3f}) | end {t1.min():.3f} to "
          f"{t1.max():.3f} s (5/25/50/75/95th percentiles {' / '.join(f'{np.percentile(t1, k):.2f}' for k in (5, 25, 50, 75, 95))}) "
          f"| pre-stimulus share, median {np.median(pre):.3f}", flush=True)
    return out


# --- 2. the windowed reruns --------------------------------------------------------------------
def one(sd, win, E, axes, Erand, axrand):
    """run_subject in a worker, with the window set (or cleared) for this call only."""
    for v in ('WIN_LO', 'WIN_HI', 'POSTONLY'):
        os.environ.pop(v, None)
    if win is not None:
        os.environ['WIN_LO'], os.environ['WIN_HI'] = repr(win[0]), repr(win[1])
    return FQ.run_subject(sd, E, axes, Erand, axrand)


def run(exp, label, win, E, axes, Erand, axrand):
    subs = list_subjects(exp)
    R = Parallel(n_jobs=16)(delayed(one)(s, win, E, axes, Erand, axrand) for s in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}

    def gc(k):                                   # as in main(): present, then finite
        v = np.array([RES[s][k] for s in SID if k in RES[s]], float)
        return v[np.isfinite(v)]

    ref = json.load(open(os.path.join(SCR, f'fqw2m_multitarget_exp{exp}.json')))['summary']
    span = 'whole released epoch' if win is None else f'{win[0]:g} <= t < {win[1]:g} s'
    print(f"\n== {NAME[exp]} (exp_{exp}), {span}: {len(subs)} folders, {len(SID)} usable", flush=True)
    print(f"  {'regime':12s}{'rating':14s}{'column':12s}{'rho':>9s}{'t p':>11s}{'Wilcoxon p':>12s}"
          f"{'   reproduces stored' if win is None else ''}")
    cells, all_match = {}, True
    for reg in FQ.REGIMES:
        for d in FQ.DIMS:
            if not len(gc(f'{d}|raw|{reg}')):
                continue
            for key, lab, refk in COLS:
                v, nl = gc(f'{d}|{key}|{reg}'), gc(f'NULL|{d}|{key}|{reg}')
                if len(v) != len(nl) or len(v) < 3:
                    continue
                pt, pw = both(v, nl)
                mean = float(v.mean())
                tag = ''
                if win is None:
                    st = ref[reg][d]
                    match = abs(mean - st[{'raw': 'raw', 'mag': 'mag', 'all': 'allctrl'}[key]]) < 1e-12
                    if refk is not None:
                        match &= abs(pt - st[refk]) <= 1e-9 * max(st[refk], 1e-12)
                    all_match &= match
                    tag = f"   {'yes' if match else 'NO'}"
                if d == 'intensity':
                    print(f"  {reg:12s}{d:14s}{lab:12s}{mean:>+9.4f}{pt:>11.4g}{pw:>12.4g}{tag}", flush=True)
                cells[f'{reg}|{d}|{key}'] = dict(rho=mean, p_t=pt, p_wilcoxon=pw, n=len(v),
                                                 opposite_sides=bool((pt < .05) != (pw < .05)))
    if win is None:
        print(f"  every whole-epoch mean and t-test reproduces fqw2m_multitarget_exp{exp}.json: {all_match}")
    per = {s: {k: RES[s].get(f'intensity|{k}|zs_detrend', np.nan) for k in ('raw', 'mag', 'all')}
           for s in SID}
    return dict(window=win, n_usable=len(SID), participants=SID, cells=cells,
                reproduces_stored=(bool(all_match) if win is None else None),
                per_participant_zs_detrend_intensity=per)


# --- 3. whole epoch against post-stimulus only, paired --------------------------------------------
def paired(a, b, exp):
    ids = sorted(set(a['participants']) & set(b['participants']))
    assert len(ids) == a['n_usable'] == b['n_usable'], 'the two runs must keep the same participants'
    out = {}
    print(f"\n  {NAME[exp]}, zs-detrend intensity, whole epoch against post-stimulus only (n = {len(ids)})")
    for k, lab in (('raw', 'raw'), ('mag', '|magnitude'), ('all', 'composite')):
        w = np.array([a['per_participant_zs_detrend_intensity'][s][k] for s in ids])
        p = np.array([b['per_participant_zs_detrend_intensity'][s][k] for s in ids])
        pt, pw = both(w, p)
        out[k] = dict(whole=float(w.mean()), post=float(p.mean()), diff=float((w - p).mean()),
                      p_t=pt, p_wilcoxon=pw, whole_above_post=int((w > p).sum()), n=len(ids))
        print(f"    {lab:12s} whole {w.mean():+.4f}  post {p.mean():+.4f}  difference {(w - p).mean():+.4f}"
              f"  paired t p = {pt:.3f}  Wilcoxon p = {pw:.3f}  whole > post in {(w > p).sum()}/{len(ids)}")
    return out


# --- 4. Int-B1: does the epoch length track the ratings? -----------------------------------------
def length_vs_rating():
    res = {d: dict(within_participant=[], within_odorant=[]) for d in FQ.DIMS}
    ends = []
    for sd in list_subjects(1):
        try:
            d = load_subject(sd)
        except Exception:
            continue                                   # the two folders the alignment gate drops
        e, od = d['t_end'], d['odor']
        ends.append(e)
        for k in FQ.DIMS:
            y = d[k]; ok = np.isfinite(y)
            res[k]['within_participant'].append(float(spearmanr(e[ok], y[ok]).correlation))
            w = []
            for o in np.unique(od[ok]):
                s = ok & (od == o)
                if s.sum() >= 5 and np.std(y[s]) > 0 and np.std(e[s]) > 0:
                    w.append(spearmanr(e[s], y[s]).correlation)
            res[k]['within_odorant'].append(float(np.mean(w)))
    ends = np.concatenate(ends)
    print(f"\n  Int-B1: {len(res['intensity']['within_odorant'])} aligned participants, {ends.size} trials; "
          f"epoch end median {np.median(ends):.2f} s over these trials")
    out = dict(n_participants=len(res['intensity']['within_odorant']), n_trials=int(ends.size),
               end_median_aligned_trials=float(np.median(ends)))
    for k in FQ.DIMS:
        a, w = np.array(res[k]['within_participant']), np.array(res[k]['within_odorant'])
        pa, pw_t, pw_w = (float(ttest_1samp(a, 0).pvalue), float(ttest_1samp(w, 0).pvalue),
                          float(wilcoxon(w).pvalue))
        out[k] = dict(within_participant_mean=float(a.mean()), within_participant_p_t=pa,
                      within_odorant_mean=float(w.mean()), within_odorant_p_t=pw_t,
                      within_odorant_p_wilcoxon=pw_w)
        print(f"    {k:13s} epoch length vs rating: within participant {a.mean():+.3f} (t p = {pa:.3g}); "
              f"within odorant {w.mean():+.3f} (t p = {pw_t:.3g}, Wilcoxon p = {pw_w:.3g})")
    return out


def main():
    print(f"[Rebuttal r21: Int-B epochs and post-stimulus-only features] {FQ.NNULL} matched nulls | "
          f"in-fold detrending | {FQ.NRAND} random codes\n", flush=True)
    print("1. Released epochs (every trial of every folder)")
    out = dict(epochs={NAME[e]: epochs(e) for e in (2, 1)})
    E, axes, Erand, axrand = codes()
    print("\n2. zero-shot and in-fold reruns of fqw2m_multitarget.run_subject (intensity rows shown;"
          " every rating dimension is saved)")
    runs = {f'{NAME[e]}|{lab}': run(e, lab, win, E, axes, Erand, axrand) for e, lab, win in RUNS}
    out['runs'] = runs
    print("\n3. Whole epoch against post-stimulus only")
    out['paired'] = {NAME[e]: paired(runs[f'{NAME[e]}|whole'], runs[f'{NAME[e]}|post'], e) for e in (2, 1)}
    print("\n4. Int-B1 epoch length against the ratings")
    out['int_b1_length_vs_rating'] = length_vs_rating()
    json.dump(out, open(os.path.join(OUT, 'r21_intb_epochs.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r21_intb_epochs.json")


if __name__ == '__main__':
    main()
