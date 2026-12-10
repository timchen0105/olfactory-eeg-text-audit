"""
KATO — do OTHER text/perception targets become alignable once trial-averaging boosts SNR?
=========================================================================================
Rationale, and why this is NOT one of the seven dead routes. The seven "make text matter" attempts
all compared a DIFFERENCE between two arms (text vs random code), and averaging lifts both arms
equally, so it could not help. THIS question is different: "does target X have ANY signal at all?"
is a single-arm test against a null, and averaging is a genuine power boost for exactly that.
Intensity was the only alignable axis we ever found; if quality / pleasantness / trigeminal signals
exist but are noise-limited, averaging should reveal them.

Kato is the right substrate: INTERLEAVED (no block/time confound), 10 perceptually diverse odors,
22 subjects, and by far the richest target inventory in the project:
  intensity                (22,10)      panel scalar         [previously: Cyc-outlier driven]
  pleasantness_duringEEG   (22,10)      panel scalar         [previously: null after drop-Cyc]
  trigeminal               (22,10)      ** NEVER TESTED **   pungency / nasal irritation
  unip_pleasant            (22,10)      ** NEVER TESTED **   unipolar pleasantness
  unip_unpleasant          (22,10)      ** NEVER TESTED **   unipolar unpleasantness
  quality                  (22,44,10)   ** 44 descriptors ** the real semantic target
plus TEXT axes built from the independent canonical odor-character descriptions (DESC), including a
NEW pungent/irritating axis matched to the trigeminal target, and open-set text RETRIEVAL over the
10 descriptions.

AVERAGING. For a per-odor target, "averaging k trials" means building super-samples on the TRAINING
side: trials of the same odor are averaged in groups of k, so the ridge sees fewer but cleaner
samples (k=all -> one prototype per odor). The test side of the leave-one-odor-out response matrix is
already a full prototype, so this is the only axis where averaging can act.

TRAPS HANDLED (each has bitten this project before):
  * WINDOW SHOPPING. A 5-window x 7-target grid is a p-hacking machine. ONE window is pre-declared:
    the widest, selection-free `100_1300`. The paper-motivated early window `100_600` is reported
    once, separately, as a secondary check -- not mixed into the sweep.
  * COMPLEMENT-MEAN ARTIFACT. Leave-one-odor-out with a per-fold intercept makes the null floor ~-0.9,
    not 0. We use the response-matrix formulation (no per-fold intercept) so predicted = W @ s, and
    the null is the SHUFFLE-TARGET distribution, not zero.
  * Cyc OUTLIER. Every target is reported twice: all 10 odors and drop-Cyc (the intense+unpleasant
    outlier that manufactured the original intensity result).
  * MULTIPLE TARGETS. 5 scalars + 3 text axes + 44 quality dims. Scalars/axes get Bonferroni over the
    number of scalar+axis targets; the 44 quality dims get BH-FDR, and the multivariate profile RSA
    is reported as the single omnibus test for quality.
  * RANDOM-VECTOR ACID. A random per-odor scalar must stay null at every k, else the machinery leaks.
"""
import os, io, json, zipfile, warnings, numpy as np, h5py

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 2 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir)))
# -----------------------------------------------------------------------------
warnings.filterwarnings('ignore'); os.chdir(PROJECT_ROOT)
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
import sys
SCR = SCRIPT_DIR
sys.path.insert(0, SCR)
from kato_plan1_valence import (list_subjects, load_subject, h5r, ODOR_ABBR, DESC, zscore,
                                PLEASANT_ANCHORS, UNPLEASANT_ANCHORS, ALPHA)
from scipy.stats import spearmanr, rankdata
from joblib import Parallel, delayed

NPERM = 5000
# NOTE (found while the first run was in flight): k=0 ("one prototype per odor") is STRUCTURALLY
# IMPOSSIBLE with the leave-one-odor-out guard -- 9 training odors x 1 super-sample = 9 samples, which
# fails `len(ytr) < max(9, n)` = 10, so every fold is skipped, rho comes back nan, and the p-value
# computation `sum(gn >= nan) = 0` then printed a bogus `p = 1/5001 = 0.000` WITH A SIGNIFICANCE STAR.
# The same defect appeared in the perfume script. Structurally impossible cells must print "--" and
# never carry a significance mark. k=0 is removed and the printer now guards on nan.
KS = [1, 2, 4, 8]
WIN_PRIMARY = '100_1300'                  # pre-declared: widest, no window selection
WIN_SECONDARY = '100_600'                 # paper's own response window (100-350 ms peak)
PUNGENT_ANCHORS = ['a pungent irritating smell that stings the nose',
                   'a sharp acrid burning sensation in the nostrils',
                   'an irritating chemical smell that makes the nose tingle']
BLAND_ANCHORS = ['a smooth mild smell with no irritation',
                 'a gentle soft scent that does not sting',
                 'a mellow odor with no nasal bite']
INTENSE_ANCHORS = ['a very strong intense overpowering smell',
                   'a powerful concentrated pungency filling the air',
                   'an extremely strong smell']
FAINT_ANCHORS = ['a very faint barely detectable smell',
                 'a weak trace of scent that is hard to notice',
                 'an almost imperceptible odor']


def group_average(X, y, odors, k, rng):
    """Average trials of the same odor into groups of k -> (Xg, yg). k=0 means one prototype/odor."""
    Xs, ys = [], []
    for o in odors:
        idx = np.where(y == o)[0]
        if len(idx) == 0:
            continue
        idx = rng.permutation(idx)
        kk = len(idx) if k == 0 else k
        n = max(1, len(idx) // kk)
        for i in range(n):
            sl = idx[i * kk:(i + 1) * kk]
            if len(sl) == 0:
                continue
            Xs.append(X[sl].mean(0)); ys.append(o)
    return np.stack(Xs), np.array(ys)


def response_matrix_avg(X, y, odors, k, seed):
    """Leave-one-odor-out response matrix on GROUP-AVERAGED training samples.
    W[o,j] = contribution of training-odor j's mean target to the zero-shot prediction of o."""
    rng = np.random.default_rng(seed)
    n = len(odors); W = np.zeros((n, n)); ok = np.ones(n, bool)
    for oi, o in enumerate(odors):
        te = y == o
        if te.sum() < 3:
            ok[oi] = False; continue
        tr_odors = [x for x in odors if x != o]
        Xtr, ytr = group_average(X, y, tr_odors, k, rng)
        if len(ytr) < max(9, n):
            ok[oi] = False; continue
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xtr_s = (Xtr - mu) / sd
        xte = ((X[te] - mu) / sd).mean(0)                      # test side = full prototype
        d = Xtr_s.shape[1]
        A = np.linalg.solve(Xtr_s.T @ Xtr_s + ALPHA * np.eye(d), Xtr_s.T)
        g = A.T @ xte
        for jj, j in enumerate(odors):
            if j != o:
                W[oi, jj] = g[ytr == j].sum()
    return W, ok


def _rho(W, ok, s):
    p = W @ s; m = ok & np.isfinite(p)
    return spearmanr(p[m], s[m]).correlation if m.sum() >= 5 else np.nan


def rowwise_spearman(P, T):
    Pr = np.apply_along_axis(rankdata, 1, P); Tr = np.apply_along_axis(rankdata, 1, T)
    Pc = Pr - Pr.mean(1, keepdims=True); Tc = Tr - Tr.mean(1, keepdims=True)
    return (Pc * Tc).sum(1) / (np.sqrt((Pc ** 2).sum(1) * (Tc ** 2).sum(1)) + 1e-12)


def group_test(Ws, s, perms):
    """real group-mean rho + shuffle-target null distribution + p."""
    real = np.nanmean([_rho(W, ok, s) for W, ok in Ws])
    permd = s[perms]; acc = np.zeros(len(perms)); cnt = 0
    for W, ok in Ws:
        m = ok & np.isfinite(W @ s)
        if m.sum() < 5:
            continue
        acc += rowwise_spearman((permd @ W.T)[:, m], permd[:, m]); cnt += 1
    gn = acc / max(cnt, 1)
    return float(real), float(gn.mean()), float((np.sum(gn >= real) + 1) / (len(perms) + 1))


def axis_of(enc, pos, neg):
    a = enc.encode(pos, normalize_embeddings=True).mean(0) - \
        enc.encode(neg, normalize_embeddings=True).mean(0)
    return a / np.linalg.norm(a)


def main():
    subs = list_subjects()
    P = 'Kato_et_al/ProcData/Perception/RawData/'
    raw = {t: h5r(P + f'{t}.mat', 'percep') for t in
           ['intensity', 'pleasantness_duringEEG', 'trigeminal', 'unip_pleasant', 'unip_unpleasant']}
    qual = h5r(P + 'quality.mat', 'percep')                     # (22, 44, 10)
    print(f"[Kato multi-target x averaging] {len(subs)} subjects | window {WIN_PRIMARY} (pre-declared)")
    print(f"  scalar targets: {list(raw)}  | quality profile {qual.shape}")
    print(f"  averaging levels k = {['all' if k == 0 else k for k in KS]} (training-side prototypes)\n",
          flush=True)

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    Etxt = enc.encode([DESC[a] for a in ODOR_ABBR], normalize_embeddings=True).astype(np.float64)
    AX = {'txt_pleasant': axis_of(enc, PLEASANT_ANCHORS, UNPLEASANT_ANCHORS),
          'txt_intense': axis_of(enc, INTENSE_ANCHORS, FAINT_ANCHORS),
          'txt_pungent': axis_of(enc, PUNGENT_ANCHORS, BLAND_ANCHORS)}

    R = Parallel(n_jobs=min(16, len(subs)))(delayed(load_subject)(s) for s in subs)
    FEAT = {s: (d, y) for s, d, y in R}
    rng0 = np.random.default_rng(0)

    SUBSETS = {'ALL 10': list(range(10)),
               'DROP Cyc': [i for i in range(10) if ODOR_ABBR[i] != 'Cyc']}
    out = {}

    for win_label, win in [('PRIMARY ' + WIN_PRIMARY, WIN_PRIMARY),
                           ('SECONDARY ' + WIN_SECONDARY, WIN_SECONDARY)]:
        for sub_name, odors in SUBSETS.items():
            n = len(odors)
            perms = np.array([rng0.permutation(n) for _ in range(NPERM)])
            # ---- build every target as a z-scored n-vector -------------------------------
            T = {t: zscore(np.nanmean(raw[t], 0)[odors]) for t in raw}
            for an, ax in AX.items():
                T[an] = zscore((Etxt @ ax)[odors])
            T['RANDOM_acid'] = zscore(rng0.standard_normal(n))
            qgrp = np.nanmean(qual, 0)                                    # (44,10)
            NSCALAR = len(T)
            bonf = 0.05 / NSCALAR
            print("=" * 118)
            print(f"  {win_label}   |   {sub_name}   |   Bonferroni over {NSCALAR} "
                  f"scalar/axis targets -> p < {bonf:.4f}")
            print("=" * 118)
            hdr = f"{'target':20s}" + "".join(
                f"{('k=' + ('all' if k == 0 else str(k))):>19s}" for k in KS)
            print(hdr)
            print(f"{'':20s}" + "".join(f"{'rho    (p)':>19s}" for _ in KS))
            Wcache = {}
            for k in KS:
                Wcache[k] = [response_matrix_avg(FEAT[s][0][win], FEAT[s][1], odors, k, 17 + i)
                             for i, s in enumerate(subs)]
            for tname, s in T.items():
                row = f"{tname:20s}"
                for k in KS:
                    real, nul, p = group_test(Wcache[k], s, perms)
                    if not np.isfinite(real):        # structurally impossible cell -> never star it
                        row += f"{'--':>19s}"
                        out.setdefault(win_label, {}).setdefault(sub_name, {}).setdefault(
                            tname, {})[f'k{k}'] = dict(rho=None, null=None, p=None,
                                                       note='too few training super-samples')
                        continue
                    star = '*' if p < bonf else (':' if p < 0.05 else ' ')
                    row += f"{real:>+12.3f} ({p:4.3f}){star}"
                    out.setdefault(win_label, {}).setdefault(sub_name, {}).setdefault(
                        tname, {})[f'k{k}'] = dict(rho=real, null=nul, p=p)
                print(row)
            print(f"  (* = p < Bonferroni {bonf:.4f};  : = p < .05 uncorrected only)")
            # ---- 44 quality descriptors: BH-FDR + multivariate omnibus -------------------
            print(f"\n  QUALITY — 44 descriptors, BH-FDR, plus the multivariate profile omnibus")
            print(f"{'k':>6s}{'#desc p<.05':>13s}{'#desc BH-FDR':>14s}{'best |rho|':>12s}"
                  f"{'profile RSA':>13s}{'RSA p':>8s}")
            for k in KS:
                ps, rs = [], []
                for di in range(qual.shape[1]):
                    sd = qgrp[di][odors]
                    if np.std(sd) < 1e-9:
                        continue
                    real, nul, p = group_test(Wcache[k], zscore(sd), perms)
                    ps.append(p); rs.append(real)
                ps = np.array(ps); rs = np.array(rs)
                order = np.argsort(ps); m = len(ps)
                bh = (ps[order] <= (np.arange(1, m + 1) / m) * 0.05)
                nbh = int(np.max(np.where(bh)[0]) + 1) if bh.any() else 0
                # multivariate omnibus: predicted 44-dim profile vs true, per odor, then mean
                prof = []
                for W, ok in Wcache[k]:
                    Q = qgrp[:, odors]                                    # (44, n)
                    Pr = (W @ Q.T).T                                      # (44, n) predicted
                    v = [spearmanr(Pr[:, i], Q[:, i]).correlation
                         for i in range(len(odors)) if ok[i]]
                    prof.append(np.nanmean(v))
                pr = float(np.nanmean(prof))
                nullprof = []
                for _ in range(200):
                    pe = rng0.permutation(len(odors))
                    vv = []
                    for W, ok in Wcache[k]:
                        Q = qgrp[:, odors][:, pe]
                        Pr = (W @ Q.T).T
                        vv.append(np.nanmean([spearmanr(Pr[:, i], Q[:, i]).correlation
                                              for i in range(len(odors)) if ok[i]]))
                    nullprof.append(np.nanmean(vv))
                pp = (np.sum(np.array(nullprof) >= pr) + 1) / 201
                print(f"{('all' if k == 0 else k):>6}{int((ps < .05).sum()):>13d}{nbh:>14d}"
                      f"{np.max(np.abs(rs)):>12.3f}{pr:>+13.3f}{pp:>8.3f}")
                out[win_label][sub_name].setdefault('QUALITY', {})[f'k{k}'] = dict(
                    n_p05=int((ps < .05).sum()), n_bh=nbh, best_abs_rho=float(np.max(np.abs(rs))),
                    profile_rsa=pr, profile_p=float(pp))
            print()
            # ---- open-set text retrieval over the 10 descriptions -----------------------
            print(f"  TEXT RETRIEVAL over the {n} odor descriptions (zero-shot, leave-one-odor-out)")
            print(f"{'k':>6s}{'Hit@1':>9s}{'chance':>8s}{'shuf-text Hit@1':>18s}{'p':>8s}")
            for k in KS:
                hits, nulls = [], []
                for W, ok in Wcache[k]:
                    Pe = W @ Etxt[odors]                                  # (n, 384) predicted
                    sim = (Pe / (np.linalg.norm(Pe, axis=1, keepdims=True) + 1e-12)) @ \
                          (Etxt[odors] / np.linalg.norm(Etxt[odors], axis=1, keepdims=True)).T
                    pick = sim.argmax(1)
                    hits.append(np.mean([pick[i] == i for i in range(n) if ok[i]]))
                    hh = []
                    for _ in range(50):
                        pe = rng0.permutation(n)
                        Es = Etxt[odors][pe]
                        Pe2 = W @ Es
                        s2 = (Pe2 / (np.linalg.norm(Pe2, axis=1, keepdims=True) + 1e-12)) @ \
                             (Es / np.linalg.norm(Es, axis=1, keepdims=True)).T
                        pk = s2.argmax(1)
                        hh.append(np.mean([pk[i] == i for i in range(n) if ok[i]]))
                    nulls.append(np.mean(hh))
                h = float(np.nanmean(hits)); nl = float(np.nanmean(nulls))
                from scipy.stats import ttest_rel
                pv = ttest_rel(np.array(hits), np.array(nulls), nan_policy='omit').pvalue
                print(f"{('all' if k == 0 else k):>6}{h:>9.3f}{1.0/n:>8.3f}{nl:>18.3f}{pv:>8.4f}")
                out[win_label][sub_name].setdefault('RETRIEVAL', {})[f'k{k}'] = dict(
                    hit1=h, chance=1.0 / n, shuf=nl, p=float(pv))
            print()

    json.dump(dict(n_subjects=len(subs), ks=KS, nperm=NPERM, window_primary=WIN_PRIMARY,
                   window_secondary=WIN_SECONDARY, results=out),
              open(os.path.join(SCR, 'kato_multitarget_averaging.json'), 'w'), indent=2)
    print("[saved] kato_multitarget_averaging.json")
    print("[read] A target counts as ALIGNABLE only if (a) it clears Bonferroni, (b) it survives "
          "DROP-Cyc, (c) the RANDOM_acid stays null at the same k, and (d) it is not confined to a "
          "single k. Averaging should RAISE rho monotonically for a real-but-noise-limited signal; a "
          "target that stays flat at ~0 as k rises is ABSENT, not merely noisy — that is the whole "
          "point of running the curve.")


if __name__ == '__main__':
    main()
