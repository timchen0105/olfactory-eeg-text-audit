"""
PERFUME — other text targets x averaging, with the leakage-proof WITHIN-RUN gold standard.
=========================================================================================
Perfume is the one dataset with genuine free-text human descriptions: `data/scent_description_en.csv`
holds 733 buyer-review phrases across the 10 scents, so a per-scent TEXT CENTROID can be built from
real language rather than from phrases we wrote. Panel ratings (21-rater `ratings.xlsx`) give intensity
and pleasantness. `semantic_labels.csv` gives the Fruity/Woody/Green taxonomy.

STRUCTURAL LIMIT, stated up front: 10 scents x 3 repetitions = 30 trials/subject, so the averaging
curve can only run k = 1, 2, 3 (k=3 IS the full prototype). Perfume cannot produce a long dose-response
curve; that is a property of the acquisition, not of the analysis.

THE CONFOUND THAT DOMINATES THIS DATASET, and the three-way design it forces. Perfume is HALF-blocked
in time (each scent confined to one half of the session, interleaved within it): EEG predicts
acquisition position at rho +0.773, and position correlates with pleasantness at
0.486. So every target must be evaluated three ways:
  RAW        no deconfounding                    -- inflated by time, not trustworthy
  CVCR       features detrended on position      -- removes time, but CAN LEAK the confound back in
                                                    (Hamdan-2023 style) precisely because position and
                                                    pleasantness are correlated
  WITHIN-RUN position held ~constant             -- ★ THE GOLD STANDARD. No leakage can fake it.
A target counts only if WITHIN-RUN supports it. A CVCR "recovery" that within-run does not confirm is
confound leakage, which is exactly how perfume's pleasantness result died before.

Targets: panel intensity, panel pleasantness, BUYER-REVIEW text centroid (retrieval over the 10 scents
+ projection on text axes), Fruity/Woody/Green label. Controls: shuffle-target null (5000 perms, free
via the response-matrix formulation, which also avoids the complement-mean floor), and a random-vector
acid that must stay null at every k.
"""
import os, sys, json, warnings, numpy as np, h5py, pandas as pd

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 2 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir)))
# -----------------------------------------------------------------------------
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = SCRIPT_DIR
sys.path.insert(0, SCR); os.chdir(PROJECT_ROOT)
from perfume_intensity_text import (load_ratings, response_matrix, _rho, rowwise_spearman,
                                    SCENTS, ORDER, zscore, bandpower, H5, ALPHA)
from perfume_cvcr import load_with_pos, detrend_feats
from scipy.stats import spearmanr, ttest_rel
from joblib import Parallel, delayed

NPERM = 5000
KS = [1, 2, 3]                          # 3 reps/scent -> k=3 is the full prototype
DESC_CSV = 'data/scent_description_en.csv'
LAB_CSV = 'data/semantic_labels.csv'
PLEAS_POS = ['a pleasant lovely delightful fragrance', 'a beautiful agreeable pleasing scent']
PLEAS_NEG = ['an unpleasant off-putting disagreeable smell', 'a harsh unappealing odor']
INT_POS = ['a strong intense heavy powerful fragrance', 'a concentrated overpowering scent']
INT_NEG = ['a light faint delicate subtle fragrance', 'a barely noticeable soft scent']


def group_average(X, y, scents, k, rng):
    Xs, ys = [], []
    for o in scents:
        idx = rng.permutation(np.where(y == o)[0])
        kk = len(idx) if k == 0 else k
        for i in range(max(1, len(idx) // kk)):
            sl = idx[i * kk:(i + 1) * kk]
            if len(sl):
                Xs.append(X[sl].mean(0)); ys.append(o)
    return np.stack(Xs), np.array(ys)


def resp_avg(X, y, scents, k, seed):
    """Leave-one-scent-out response matrix on group-averaged training samples."""
    rng = np.random.default_rng(seed)
    n = len(scents); W = np.zeros((n, n)); ok = np.ones(n, bool)
    for oi, o in enumerate(scents):
        te = y == o
        if te.sum() < 1:
            ok[oi] = False; continue
        tr_s = [x for x in scents if x != o]
        Xtr, ytr = group_average(X, y, tr_s, k, rng)
        if len(ytr) < max(6, n - 1):
            ok[oi] = False; continue
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xt = (Xtr - mu) / sd
        xte = ((X[te] - mu) / sd).mean(0)
        d = Xt.shape[1]
        A = np.linalg.solve(Xt.T @ Xt + ALPHA * np.eye(d), Xt.T)
        g = A.T @ xte
        for jj, j in enumerate(scents):
            if j != o:
                W[oi, jj] = g[ytr == j].sum()
    return W, ok


def group_test(Ws, s, perms):
    real = np.nanmean([_rho(W, ok, s) for W, ok in Ws])
    permd = s[perms]; acc = np.zeros(len(perms)); cnt = 0
    for W, ok in Ws:
        m = ok & np.isfinite(W @ s)
        if m.sum() < 4:
            continue
        acc += rowwise_spearman((permd @ W.T)[:, m], permd[:, m]); cnt += 1
    gn = acc / max(cnt, 1)
    return float(real), float(gn.mean()), float((np.sum(gn >= real) + 1) / (len(perms) + 1))


def axis_of(enc, pos, neg):
    a = enc.encode(pos, normalize_embeddings=True).mean(0) - \
        enc.encode(neg, normalize_embeddings=True).mean(0)
    return a / np.linalg.norm(a)


def main():
    gi, gp = load_ratings()
    data = load_with_pos(); subs = sorted(data)
    dsc = pd.read_csv(DESC_CSV)
    lab = pd.read_csv(LAB_CSV)
    print(f"[perfume multi-target x averaging] {len(subs)} subjects | 10 scents x 3 reps | k = {KS}")
    print(f"  buyer-review descriptions: {dsc.shape[0]} rows over "
          f"{dsc['scent_id'].nunique()} scent_ids; labels: {list(lab['original'].unique())}\n",
          flush=True)

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    # ---- per-scent BUYER-REVIEW text centroid (real human language) --------------------------
    sid_map = {}
    for s in SCENTS:
        num = ''.join(ch for ch in s if ch.isdigit())
        rows = dsc[dsc['scent_id'].astype(str).str.contains(num, na=False)]
        txt = [str(t) for t in rows['description_en'].dropna().tolist()][:60]
        sid_map[s] = txt
    have = {s: len(v) for s, v in sid_map.items()}
    print(f"  descriptions matched per scent: {have}")
    Ecent = []
    for s in SCENTS:
        t = sid_map[s] if sid_map[s] else ['a pleasant perfume fragrance']
        e = enc.encode(t, normalize_embeddings=True).astype(np.float64).mean(0)
        Ecent.append(e / (np.linalg.norm(e) + 1e-12))
    Ecent = np.stack(Ecent)                                             # (10, 384)
    AXp = axis_of(enc, PLEAS_POS, PLEAS_NEG); AXi = axis_of(enc, INT_POS, INT_NEG)
    labmap = {str(r['scent_no']): str(r['original']) for _, r in lab.iterrows()}
    labvec = np.array([hash(labmap.get(s, '?')) % 3 for s in SCENTS], float)   # crude 3-way code
    rng0 = np.random.default_rng(0)

    TARGETS = {
        'panel_intensity': zscore(gi),
        'panel_pleasant': zscore(gp),
        'buyerTXT_axis_pleasant': zscore(Ecent @ AXp),
        'buyerTXT_axis_intense': zscore(Ecent @ AXi),
        'semantic_label_3way': zscore(labvec),
        'RANDOM_acid': zscore(rng0.standard_normal(10)),
    }
    perms10 = np.array([rng0.permutation(10) for _ in range(NPERM)])
    bonf = 0.05 / (len(TARGETS) - 1)
    out = {}

    for cond in ['RAW', 'CVCR']:
        print("=" * 112)
        print(f"  {cond}   (leave-one-scent-out, 10 scents)   |   Bonferroni p < {bonf:.4f}")
        print("=" * 112)
        print(f"{'target':26s}" + "".join(f"{('k=' + str(k)):>19s}" for k in KS))
        Wc = {}
        for k in KS:
            Wc[k] = [resp_avg(detrend_feats(data[s][0], data[s][2]) if cond == 'CVCR' else data[s][0],
                              data[s][1], list(range(10)), k, 41 + i) for i, s in enumerate(subs)]
        for tn, sv in TARGETS.items():
            row = f"{tn:26s}"
            for k in KS:
                real, nul, p = group_test(Wc[k], sv, perms10)
                star = '*' if p < bonf else (':' if p < .05 else ' ')
                row += f"{real:>+12.3f} ({p:4.3f}){star}"
                out.setdefault(cond, {}).setdefault(tn, {})[f'k{k}'] = dict(rho=real, null=nul, p=p)
            print(row)
        # open-set retrieval over the 10 buyer-review centroids
        print(f"\n  BUYER-REVIEW text RETRIEVAL over 10 scent centroids (chance {1/10:.3f})")
        print(f"{'k':>4s}{'Hit@1':>9s}{'shuf-text':>11s}{'p':>8s}")
        for k in KS:
            hits, nulls = [], []
            for W, ok in Wc[k]:
                Pe = W @ Ecent
                sim = (Pe / (np.linalg.norm(Pe, axis=1, keepdims=True) + 1e-12)) @ Ecent.T
                pk = sim.argmax(1)
                hits.append(np.mean([pk[i] == i for i in range(10) if ok[i]]))
                hh = []
                for _ in range(50):
                    pe = rng0.permutation(10); Es = Ecent[pe]
                    P2 = W @ Es
                    s2 = (P2 / (np.linalg.norm(P2, axis=1, keepdims=True) + 1e-12)) @ Es.T
                    p2 = s2.argmax(1)
                    hh.append(np.mean([p2[i] == i for i in range(10) if ok[i]]))
                nulls.append(np.mean(hh))
            h, nl = float(np.nanmean(hits)), float(np.nanmean(nulls))
            pv = ttest_rel(np.array(hits), np.array(nulls), nan_policy='omit').pvalue
            print(f"{k:>4d}{h:>9.3f}{nl:>11.3f}{pv:>8.4f}")
            out[cond].setdefault('RETRIEVAL', {})[f'k{k}'] = dict(hit1=h, shuf=nl, p=float(pv))
        print()

    # ---- ★ WITHIN-RUN gold standard (position held ~constant; leakage-proof) ----------------
    print("=" * 112)
    print("  ★ WITHIN-RUN GOLD STANDARD — position held ~constant, no leakage possible")
    print("     (2 runs of 5 scents; a target counts ONLY if it survives here)")
    print("=" * 112)
    RUNS = ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9])
    perms5 = np.array([rng0.permutation(5) for _ in range(3000)])
    print(f"{'target':26s}" + "".join(f"{('k=' + str(k)):>19s}" for k in KS))
    for tn, sv_full in TARGETS.items():
        row = f"{tn:26s}"
        for k in KS:
            reals, accs, cnt = [], np.zeros(3000), 0
            for i, s in enumerate(subs):
                X, y, pos = data[s]
                for run in RUNS:
                    W, ok = resp_avg(X, y, run, k, 77 + i)
                    sv = zscore(sv_full[run])
                    reals.append(_rho(W, ok, sv))
                    m = ok & np.isfinite(W @ sv)
                    if m.sum() < 4:
                        continue
                    pd_ = sv[perms5]
                    accs += rowwise_spearman((pd_ @ W.T)[:, m], pd_[:, m]); cnt += 1
            rm = float(np.nanmean(reals)) if np.any(np.isfinite(reals)) else np.nan
            # A run holds only 5 scents x 3 reps, so k>=2 leaves <6 training super-samples and every
            # fold is skipped -> rho is nan. Printing a p for that produced a bogus starred cell in the
            # first run; a structurally impossible cell must read "--", never a significance mark.
            if not np.isfinite(rm) or cnt == 0:
                row += f"{'--':>19s}"
                out.setdefault('WITHIN_RUN', {}).setdefault(tn, {})[f'k{k}'] = dict(
                    rho=None, p=None, note='structurally impossible: <6 training super-samples')
                continue
            gn = accs / cnt
            p = float((np.sum(gn >= rm) + 1) / 3001)
            star = '*' if p < bonf else (':' if p < .05 else ' ')
            row += f"{rm:>+12.3f} ({p:4.3f}){star}"
            out.setdefault('WITHIN_RUN', {}).setdefault(tn, {})[f'k{k}'] = dict(rho=rm, p=p)
        print(row)

    json.dump(dict(n_subjects=len(subs), ks=KS, nperm=NPERM, results=out),
              open(os.path.join(SCR, 'perfume_multitarget_averaging.json'), 'w'), indent=2)
    print(f"\n[saved] perfume_multitarget_averaging.json")
    print("[read] Trust ONLY the WITHIN-RUN block. RAW is inflated by the time confound (EEG->position "
          "rho +0.773) and CVCR can leak it back because position correlates with pleasantness (0.486). "
          "A target that looks good under CVCR but is null within-run is confound leakage, which is how "
          "perfume's pleasantness result died before. Note k=3 IS the full prototype here, so a flat "
          "curve is a structural ceiling (3 reps/scent), not evidence of absence.")


if __name__ == '__main__':
    main()
