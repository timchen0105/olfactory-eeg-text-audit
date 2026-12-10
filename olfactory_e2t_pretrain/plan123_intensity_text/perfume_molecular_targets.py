"""
PERFUME — chemistry-derived targets under the CURRENT protocol, with trial averaging.
=====================================================================================
WHY RE-DO THIS. `molecular_target_rsa.py` already tested molecular targets and found them null
(plain RSA r = −0.014, perm p = .897; Morgan/Tanimoto −0.130, p = .199; the reweighted R = 0.419 sat
exactly on its own null mean of 0.422, i.e. reweighting-floor, not signal). But that test has two
defects we only learned about later:
  1. it was RSA against the `perfume_decoding_rsa` neural RDM — and we subsequently established that
     perfume's decoding is dominated by the acquisition-time confound (EEG→position rho +0.773), so
     the neural RDM itself was confounded;
  2. it used neither the leave-one-scent-out response-matrix protocol we now use everywhere, nor
     trial averaging, nor any position control.
The perfume "scents" are almost all SINGLE AROMA CHEMICALS (Methyl Benzoate, Helional,
cis-3-Hexenyl Acetate, Benzyl Acetate, Ebanol, ...), so physicochemical descriptors are well defined
here — unlike a commercial fragrance mixture.

⚠️ TWO HONEST LIMITS, STATED BEFORE ANY NUMBERS:
  * Only **8 of 10** scents have a PubChem SMILES. Toscanol (No.46) and Velvion (No.50) are trade
    names for captives; **their SMILES are NOT invented here.**
  * Those two happen to fall one in each run, so the WITHIN-RUN gold standard would leave **4 scents
    per run** — a 4-point Spearman is not interpretable, so within-run is NOT reported for the
    molecular arm. That removes our usual leakage check, so a REPLACEMENT check is used:
    **corr(descriptor, mean acquisition position)**. If a descriptor is uncorrelated with position,
    a positive decoding result for it cannot be the time confound wearing a chemical mask. This
    works at n=8 where a partial or a within-run split does not.

TARGETS: the 11 RDKit descriptors individually (MolWt, LogP, TPSA, HBA, HBD, RotBonds, AromaticRings,
Rings, FractionCSP3, HeavyAtoms, Heteroatoms), their first principal component, plus two
non-crowd expert targets that cover all 10 scents — the perfumer's LEXICON (SBERT) and the 7-way
perfumery CATEGORY. Trial averaging k = 1, 2, 3 (3 reps/scent is the ceiling).
CORRECTION: the 11 descriptors are strongly inter-correlated, so Bonferroni would be wrong here for
the same reason it was wrong for the 8 rating scales — a MAX-STATISTIC permutation across all
descriptors is used instead.
"""
import os, sys, json, warnings, numpy as np, pandas as pd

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
from perfume_intensity_text import response_matrix, _rho, rowwise_spearman, SCENTS, zscore, ALPHA
from perfume_cvcr import load_with_pos, detrend_feats
from scipy.stats import spearmanr

NPERM = 20000
DESCJ = os.path.join(SCR, 'perfume_molecular_desc.json')
EXPERT = {'No.31': 'sugar apple tropical fruit', 'No.38': 'floral', 'No.22': 'elegant aromatic fresh',
          'No.25': 'banana fresh apple guava', 'No.46': 'anise pepper',
          'No.12': 'fresh tangerine pomelo grapefruit', 'No.50': 'musk dry woods',
          'No.14': 'fresh forest', 'No.13': 'sandalwood fresh', 'No.4': 'floral banana'}
CATEG = {'No.31': 'Floral', 'No.38': 'Floral', 'No.22': 'Green', 'No.25': 'Fruity',
         'No.46': 'Mossy Woods', 'No.12': 'Citrus', 'No.50': 'Dry Woods', 'No.14': 'Mossy Woods',
         'No.13': 'Woody Oriental', 'No.4': 'Fruity'}


def group_avg(X, y, scents, k, rng):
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
    rng = np.random.default_rng(seed)
    n = len(scents); W = np.zeros((n, n)); ok = np.ones(n, bool)
    for oi, o in enumerate(scents):
        te = y == o
        if te.sum() < 1:
            ok[oi] = False; continue
        Xtr, ytr = group_avg(X, y, [x for x in scents if x != o], k, rng)
        if len(ytr) < max(6, n - 1):
            ok[oi] = False; continue
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Z = (Xtr - mu) / sd
        xte = ((X[te] - mu) / sd).mean(0)
        g = (np.linalg.solve(Z.T @ Z + ALPHA * np.eye(Z.shape[1]), Z.T)).T @ xte
        for jj, j in enumerate(scents):
            if j != o:
                W[oi, jj] = g[ytr == j].sum()
    return W, ok


def maxstat(Ws, T, perms):
    """-> real rho per target, and the family-wise MAX-statistic null across targets."""
    per = np.zeros((T.shape[0], perms.shape[0])); real = np.zeros(T.shape[0])
    for si in range(T.shape[0]):
        s = T[si]
        real[si] = np.nanmean([_rho(W, ok, s) for W, ok in Ws])
        permd = s[perms]; acc = np.zeros(perms.shape[0]); cnt = 0
        for W, ok in Ws:
            m = ok & np.isfinite(W @ s)
            if m.sum() < 4:
                continue
            acc += rowwise_spearman((permd @ W.T)[:, m], permd[:, m]); cnt += 1
        per[si] = acc / max(cnt, 1)
    return real, per, per.max(0)


def main():
    D = json.load(open(DESCJ))
    names = D['names']
    have = [s for s in SCENTS if s in D['desc']]
    idx8 = [SCENTS.index(s) for s in have]
    M = np.stack([D['desc'][s] for s in have])                      # (8, 11)
    data = load_with_pos(); subs = sorted(data)
    print(f"[perfume molecular targets] {len(subs)} subjects | {len(have)}/10 scents with SMILES")
    print(f"  missing (trade names, SMILES NOT invented): "
          f"{[s for s in SCENTS if s not in D['desc']]}")
    print(f"  ⚠ within-run impossible for this arm (those two fall one per run -> 4 scents/run)\n")

    # ---------- replacement leakage check: is any descriptor confounded with acquisition time? ----
    pos_mean = np.zeros(10)
    for i in range(10):
        v = [data[s][2][data[s][1] == i].mean() for s in subs]
        pos_mean[i] = np.mean(v)
    print("=" * 90)
    print("  LEAKAGE CHECK (replaces within-run): corr(descriptor, mean acquisition position)")
    print("=" * 90)
    print(f"{'descriptor':14s}{'r with position':>18s}{'|r|>0.6?':>10s}")
    posr = {}
    for j, n in enumerate(names):
        r = spearmanr(M[:, j], pos_mean[idx8]).correlation
        posr[n] = float(r)
        print(f"{n:14s}{r:>+18.3f}{'⚠ YES' if abs(r) > 0.6 else '':>10s}")
    print(f"\n  (a descriptor uncorrelated with position cannot produce a time-confound positive)")

    # ---------- targets ----------
    Mz = (M - M.mean(0)) / (M.std(0) + 1e-12)
    pc1 = np.linalg.svd(Mz - Mz.mean(0), full_matrices=False)[2][0] @ Mz.T
    T8 = np.vstack([np.stack([zscore(M[:, j]) for j in range(M.shape[1])]), zscore(pc1)])
    T8_names = names + ['PC1_descriptors']
    rng = np.random.default_rng(0)
    T8 = np.vstack([T8, zscore(rng.standard_normal(len(have)))]); T8_names = T8_names + ['RANDOM_acid']
    perms8 = np.array([rng.permutation(len(have)) for _ in range(NPERM)])

    out = {'position_corr': posr}
    for cond in ['RAW', 'CVCR']:
        print("\n" + "=" * 90)
        print(f"  {cond}   |   molecular descriptors, {len(have)} scents, trial averaging k=1,2,3")
        print(f"           MAX-STATISTIC family-wise p across all {len(T8_names)-1} chemistry targets")
        print("=" * 90)
        print(f"{'target':18s}" + "".join(f"{('k='+str(k)):>22s}" for k in (1, 2, 3)))
        print(f"{'':18s}" + "".join(f"{'rho  (unc / FWE)':>22s}" for _ in (1, 2, 3)))
        cell = {}
        for k in (1, 2, 3):
            Ws = [resp_avg(detrend_feats(data[s][0], data[s][2]) if cond == 'CVCR' else data[s][0],
                           data[s][1], idx8, k, 31 + i) for i, s in enumerate(subs)]
            real, per, mx = maxstat(Ws, T8, perms8)
            cell[k] = (real, per, mx)
        for si, nm in enumerate(T8_names):
            row = f"{nm:18s}"
            for k in (1, 2, 3):
                real, per, mx = cell[k]
                r = real[si]
                pu = (np.sum(per[si] >= r) + 1) / (NPERM + 1)
                pf = (np.sum(mx >= r) + 1) / (NPERM + 1)
                row += f"{r:>+10.3f} ({pu:4.3f}/{pf:4.3f})"
                out.setdefault(cond, {}).setdefault(nm, {})[f'k{k}'] = dict(
                    rho=float(r), p_unc=float(pu), p_fwe=float(pf))
            print(row)

    # ---------- expert lexicon + 7-way category, all 10 scents, incl. WITHIN-RUN ----------
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    Eex = enc.encode([EXPERT[s] for s in SCENTS], normalize_embeddings=True).astype(np.float64)
    cats = sorted(set(CATEG.values()))
    truec = np.array([cats.index(CATEG[s]) for s in SCENTS])
    print("\n" + "=" * 90)
    print(f"  EXPERT perfumery lexicon (retrieval over 10) and {len(cats)}-way CATEGORY — all 10 scents")
    print("=" * 90)
    print(f"{'condition':14s}{'lexicon Hit@1':>15s}{'shuf':>8s}{'chance':>8s}"
          f"{'category acc':>14s}{'majority':>10s}")
    from scipy.stats import ttest_rel
    for cond in ['RAW', 'CVCR', 'WITHIN-RUN']:
        hits, shufs, cacc = [], [], []
        blocks = ([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]] if cond == 'WITHIN-RUN' else [list(range(10))])
        for s in subs:
            X, y, pos = data[s]
            Xc = detrend_feats(X, pos) if cond == 'CVCR' else X
            for blk in blocks:
                W, ok = resp_avg(Xc, y, blk, 1, 7)
                E = Eex[blk]
                P = W @ E
                Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
                En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
                pk = (Pn @ En.T).argmax(1)
                hits.append(np.mean([pk[i] == i for i in range(len(blk)) if ok[i]]))
                hh = []
                for _ in range(100):
                    pe = rng.permutation(len(blk)); Es = E[pe]
                    P2 = W @ Es
                    P2n = P2 / (np.linalg.norm(P2, axis=1, keepdims=True) + 1e-12)
                    E2n = Es / (np.linalg.norm(Es, axis=1, keepdims=True) + 1e-12)
                    pk2 = (P2n @ E2n.T).argmax(1)
                    hh.append(np.mean([pk2[i] == i for i in range(len(blk)) if ok[i]]))
                shufs.append(np.mean(hh))
                tc = truec[blk]
                Ec = enc.encode([f'a {c.lower()} perfume' for c in cats],
                                normalize_embeddings=True).astype(np.float64)
                Pc = W @ Ec[tc]
                Pcn = Pc / (np.linalg.norm(Pc, axis=1, keepdims=True) + 1e-12)
                Ecn = Ec / (np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-12)
                pkc = (Pcn @ Ecn.T).argmax(1)
                cacc.append(np.mean([pkc[i] == tc[i] for i in range(len(blk)) if ok[i]]))
        h, sh, ca = np.array(hits), np.array(shufs), np.array(cacc)
        maj = max(np.bincount(truec)) / 10.0
        ch = 1.0 / (5 if cond == 'WITHIN-RUN' else 10)
        print(f"{cond:14s}{h.mean():>15.3f}{sh.mean():>8.3f}{ch:>8.3f}{ca.mean():>14.3f}{maj:>10.3f}")
        out.setdefault('EXPERT', {})[cond] = dict(hit1=float(h.mean()), shuf=float(sh.mean()),
                                                  chance=ch, cat_acc=float(ca.mean()),
                                                  majority=float(maj))
    json.dump(out, open(os.path.join(SCR, 'perfume_molecular_targets.json'), 'w'), indent=2)
    print(f"\n[saved] perfume_molecular_targets.json")
    print("[read] A chemistry target counts only if its FWE p (max-statistic across all descriptors) "
          "is < .05 AND its position correlation is low — otherwise a 'chemical' positive is the "
          "acquisition clock. Note the power ceiling: 8 scents means an 8-point Spearman, so a NULL "
          "here is weak evidence of absence; a POSITIVE would be the informative outcome.")


if __name__ == '__main__':
    main()
