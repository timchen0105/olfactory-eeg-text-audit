"""
PLAN 1 (honest weak-positive attempt): does within-subject olfactory EEG align to the
TEXT VALENCE axis of independent odor descriptions -- zero-shot across held-out odors?
==========================================================================================
This FIXES the two flaws of Route 1 (kato_affect_align.py):
  (1) Route 1 tested per-subject rho vs 0 (ttest_1samp(rv,0)). But LOO-odor + correlation has a
      complement-mean null FLOOR ~ -0.9, NOT 0. The correct test = REAL vs the SHUFFLE-TEXT
      null DISTRIBUTION. Route 1's within real -0.66 was actually +0.11 LESS-negative than its
      randEEG -0.77 but that gap was never significance-tested. THIS script tests it properly.
  (2) Route 1's text target was built from the tertile of the subjects' OWN pleasantness ratings
      (semi-circular). HERE the text is an INDEPENDENT standard odor-character description
      (chemical identity -> canonical odor character), grounded, not derived from EEG-subject
      ratings. We VALIDATE that its valence projection tracks the panel pleasantness.

Design: per subject, leave-one-ODOR-out (Kato interleaved => no block/time confound at the odor
level). Ridge EEG_trial -> (text valence score of its odor). Predict the held-out odor's valence
zero-shot. Metric = Spearman(predicted, true text-valence) over the 10 odors. Because ridge is
linear, the whole LOO reduces to a per-subject 10x10 RESPONSE matrix W (W[o,j] = weight of training
odor j in the held-out prediction of o), so predicted = W @ s for ANY axis score vector s, and
5000-perm shuffle-text nulls are just matrix-vector products (free). Group p = fraction of shared
permutations whose across-subject mean rho >= the real across-subject mean rho.

Controls:
  * shuffle-text null (permute odor<->valence-score assignment) -> the CORRECT null (same
    complement-mean floor). Group perm p.
  * random-scalar target acid: replace text-valence with random per-odor scalars -> must be null.
  * intensity confound: also correlate predictions with panel INTENSITY, and PARTIAL intensity out
    of the valence alignment (Cyc is both most-unpleasant AND most-intense).
  * drop-Cyc robustness (recompute on the 9 non-outlier odors).
  * multiple windows (late/wide are prior-motivated: amp-RSA magnitude & pleasantness partial-RSA
    were late in the window scan; flagged, not cherry-picked).

CPU-parallel over subjects; OMP_NUM_THREADS=1.  ~1-2 min.
"""
import os, io, json, zipfile, tempfile, warnings, numpy as np, h5py

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 2 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir)))
# -----------------------------------------------------------------------------
warnings.filterwarnings('ignore'); os.chdir(PROJECT_ROOT)
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
from scipy.stats import spearmanr, rankdata
from joblib import Parallel, delayed

SCR = SCRIPT_DIR
ZIP = 'raw_data/external_olfactory/kato_pnas2022/Kato_et_al.zip'
ODOR_CODES = [2, 3, 6, 7, 9, 10, 16, 17, 21, 22]
ODOR_ABBR  = ['Ally','Fru','Cit','Lin','Van','Ace','Hex','Pin','Cyc','4Pe']
# INDEPENDENT canonical odor-character descriptions (chemical identity from Kato 2022 PNAS methods;
# character from standard perfumery/odor references -- NOT derived from the EEG subjects' ratings).
DESC = {
 'Ally':'a sweet fruity pineapple tropical candy-like scent',        # allyl caproate
 'Fru' :'a sweet fruity apple jam-like scent',                       # fructone
 'Cit' :'a fresh zesty lemon citrus scent',                          # citral
 'Lin' :'a floral fresh lavender citrus woody scent',                # linalool
 'Van' :'a sweet creamy vanilla balsamic scent',                     # vanillin
 'Ace' :'a sweet floral almond cherry hawthorn scent',               # acetophenone
 'Hex' :'a green grassy leafy fatty apple-peel smell',               # hexanal
 'Pin' :'a sharp piney resinous turpentine woody smell',             # alpha-pinene
 'Cyc' :'a foul pungent acrid animalic overpowering stench',         # cyclo- captive: panel most-unpleasant+intense
 '4Pe' :'a sour sweaty rancid cheesy pungent unpleasant smell',      # 4-pentanoic acid
}
PLEASANT_ANCHORS   = ['a pleasant lovely delightful enjoyable smell','a nice fragrant agreeable scent','a beautiful pleasing aroma']
UNPLEASANT_ANCHORS = ['a foul unpleasant disgusting off-putting smell','a nasty repulsive revolting stench','an awful sickening odor']
ALPHA  = 100.0
NBIN   = 5
BASE   = (-200., 0.)
WINDOWS = [(100,600),(300,800),(500,1000),(700,1200),(100,1300)]   # last two/wide = prior-motivated (late)
NPERM  = 5000


def list_subjects():
    z = zipfile.ZipFile(ZIP); s = set()
    for n in z.namelist():
        if n.startswith('Kato_et_al/ProcData/EEG/') and n.endswith('/erp_v1.mat'):
            s.add(n.split('/')[3])
    return sorted(s, key=lambda x: (0 if x.split('_')[0]=='KM26' else 1, int(x.split('_')[1][1:])))


def h5r(m, v):
    with h5py.File(io.BytesIO(zipfile.ZipFile(ZIP).read(m)), 'r') as f:
        return np.array(f[v])


def load_subject(sub):
    """Return sub, {window_key: X(trials x 320)}, y(trials,). Baseline-corrected amp 5-bin x 64ch."""
    m = f'Kato_et_al/ProcData/EEG/{sub}/erp_v1.mat'; z = zipfile.ZipFile(ZIP)
    fd, tmp = tempfile.mkstemp(suffix='.mat')
    try:
        with os.fdopen(fd, 'wb') as out, z.open(m) as src:
            while True:
                c = src.read(1 << 24)
                if not c: break
                out.write(c)
        with h5py.File(tmp, 'r') as f:
            log = np.array(f['log']); times = np.array(f['times']).ravel()
            keep = np.where((times >= -250.) & (times <= 1350.))[0]
            t0, t1 = int(keep[0]), int(keep[-1]) + 1
            erp = f['erp'][:, t0:t1, :64].astype(np.float64)
    finally:
        try: os.remove(tmp)
        except OSError: pass
    tt = times[t0:t1]
    X = np.transpose(erp, (0, 2, 1))                                  # (trial,64,time)
    b = (tt >= BASE[0]) & (tt <= BASE[1])
    X = X - X[:, :, b].mean(2, keepdims=True)
    codes = log[1].astype(int)
    y = np.array([ODOR_CODES.index(c) if c in ODOR_CODES else -1 for c in codes]); k = y >= 0
    X, y = X[k], y[k]
    out = {}
    for (wa, wb) in WINDOWS:
        wm = (tt >= wa) & (tt <= wb); seg = X[:, :, wm]
        idx = np.linspace(0, seg.shape[2], NBIN + 1).astype(int)
        Xb = np.stack([seg[:, :, idx[q]:idx[q+1]].mean(2) for q in range(NBIN) if idx[q+1] > idx[q]], 2)
        out[f'{wa}_{wb}'] = Xb.reshape(Xb.shape[0], -1)
    return sub, out, y


def response_matrix(X, y, odors):
    """Leave-one-odor-out linear response matrix W (n_odor x n_odor); W[o,j] = contribution of
    training-odor j's mean-target to the zero-shot prediction of held-out odor o. predicted(s)=W@s."""
    n = len(odors); W = np.zeros((n, n)); ok = np.ones(n, bool)
    for oi, o in enumerate(odors):
        tr = np.isin(y, [x for x in odors if x != o]); te = y == o
        if te.sum() < 3 or tr.sum() < 20:
            ok[oi] = False; continue
        Xtr = X[tr]; mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
        Xtr = (Xtr - mu) / sd; xte = ((X[te] - mu) / sd).mean(0)
        d = Xtr.shape[1]
        A = np.linalg.solve(Xtr.T @ Xtr + ALPHA * np.eye(d), Xtr.T)   # (d x n_tr)
        g = A.T @ xte                                                  # (n_tr,)
        ytr = y[tr]
        for jj, j in enumerate(odors):
            if j != o:
                W[oi, jj] = g[ytr == j].sum()
    return W, ok


def _rho(W, ok, s):
    p = W @ s
    m = ok & np.isfinite(p)
    if m.sum() < 5: return np.nan
    return spearmanr(p[m], s[m]).correlation


def _partial_rho(W, ok, s, ctrl):
    """Spearman(predicted, s | ctrl): partial out a control axis (e.g. intensity) from BOTH sides."""
    p = W @ s; m = ok & np.isfinite(p)
    if m.sum() < 6: return np.nan
    def resid(v):
        r = rankdata(v[m]); c = rankdata(ctrl[m]); Amat = np.column_stack([np.ones_like(c), c])
        return r - Amat @ np.linalg.lstsq(Amat, r, rcond=None)[0]
    return spearmanr(resid(p), resid(s)).correlation


def sbert_axis(enc):
    P = enc.encode(PLEASANT_ANCHORS, normalize_embeddings=True).mean(0)
    U = enc.encode(UNPLEASANT_ANCHORS, normalize_embeddings=True).mean(0)
    a = P - U; return a / np.linalg.norm(a)


def zscore(v):
    v = np.asarray(v, float); return (v - v.mean()) / (v.std() + 1e-12)


def main():
    subs = list_subjects()
    grp_ple = np.nanmean(h5r('Kato_et_al/ProcData/Perception/RawData/pleasantness_duringEEG.mat','percep'),0)
    grp_int = np.nanmean(h5r('Kato_et_al/ProcData/Perception/RawData/intensity.mat','percep'),0)

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    emb = enc.encode([DESC[a] for a in ODOR_ABBR], normalize_embeddings=True).astype(np.float64)  # (10,384)
    val_ax = sbert_axis(enc)
    s_val = zscore(emb @ val_ax)                     # TEXT valence score per odor (independent of ratings)

    # validation: does the independent text-valence track the panel pleasantness?
    vr = spearmanr(s_val, grp_ple).correlation
    print("[validate] text-valence(desc) vs panel pleasantness  Spearman = %.3f" % vr)
    print("  odor   textVal   panelPle  panelInt")
    for i, a in enumerate(ODOR_ABBR):
        print(f"  {a:5s} {s_val[i]:+7.2f} {grp_ple[i]:8.2f} {grp_int[i]:8.2f}")
    print(f"  (if this is strongly positive, the text target faithfully encodes valence)\n", flush=True)

    R = Parallel(n_jobs=min(16, len(subs)))(delayed(load_subject)(s) for s in subs)
    feats = {s: (d, y) for s, d, y in R}
    print(f"[plan1] {len(subs)} subjects | zero-shot leave-one-odor-out | {NPERM} shuffle-text perms\n", flush=True)

    rng = np.random.default_rng(0)
    rand_full = zscore(rng.standard_normal(10))                            # acid control (full 10-vec)

    def rowwise_spearman(P, T):
        """Row-wise Spearman between rows of P and rows of T (both NPERM x k)."""
        Pr = np.apply_along_axis(rankdata, 1, P); Tr = np.apply_along_axis(rankdata, 1, T)
        Pc = Pr - Pr.mean(1, keepdims=True); Tc = Tr - Tr.mean(1, keepdims=True)
        num = (Pc * Tc).sum(1)
        den = np.sqrt((Pc**2).sum(1) * (Tc**2).sum(1)) + 1e-12
        return num / den

    ALL10 = list(range(10)); DROPCYC = [i for i in range(10) if i != 8]
    results = {}
    for subset_name, odors in [('ALL 10', ALL10), ('DROP Cyc', DROPCYC)]:
        n = len(odors)
        sV = zscore(s_val[odors]); pI = zscore(grp_int[odors]); pP = zscore(grp_ple[odors])
        rT = zscore(rand_full[odors])
        perms = np.array([rng.permutation(n) for _ in range(NPERM)])       # subset-level perms
        print(f"===================  {subset_name}  ===================")
        print(f"{'window(ms)':>12s} | {'valTEXT rho':>11s}{'p':>7s} | {'|intPartial':>11s} | "
              f"{'vs panelPle':>11s} | {'vs panelInt':>11s} | {'RANDacid':>9s}{'p':>7s}", flush=True)
        results[subset_name] = {}
        for (wa, wb) in WINDOWS:
            wk = f'{wa}_{wb}'
            Ws = [response_matrix(feats[s][0][wk], feats[s][1], odors) for s in subs]
            # --- real group means ---
            real_val  = np.nanmean([_rho(W, ok, sV) for W, ok in Ws])
            real_part = np.nanmean([_partial_rho(W, ok, sV, pI) for W, ok in Ws])
            real_ple  = np.nanmean([_rho(W, ok, pP) for W, ok in Ws])
            real_int  = np.nanmean([_rho(W, ok, pI) for W, ok in Ws])
            real_rand = np.nanmean([_rho(W, ok, rT) for W, ok in Ws])
            # --- shuffle-text null: permute the subset score vector, corr predicted(W@perm) with perm ---
            def null_dist(base):
                permd = base[perms]                                        # (NPERM,n) permuted targets
                acc = np.zeros(NPERM); cnt = 0
                for W, ok in Ws:
                    m = ok & np.isfinite(W @ base)
                    if m.sum() < 5: continue
                    P = (permd @ W.T)[:, m]                                 # (NPERM, |m|) predicted
                    acc += rowwise_spearman(P, permd[:, m]); cnt += 1
                return acc / max(cnt, 1)
            gn_val = null_dist(sV); gn_rand = null_dist(rT)
            p_val  = (np.sum(gn_val >= real_val) + 1) / (NPERM + 1)
            p_rand = (np.sum(gn_rand >= real_rand) + 1) / (NPERM + 1)
            results[subset_name][wk] = dict(window=[wa, wb], val_rho=float(real_val), val_p=float(p_val),
                                            val_partial_int=float(real_part), vs_panel_ple=float(real_ple),
                                            vs_panel_int=float(real_int), rand_rho=float(real_rand),
                                            rand_p=float(p_rand), null_mean=float(gn_val.mean()),
                                            null_hi=float(np.percentile(gn_val, 95)))
            star = ' *' if p_val < 0.05 else ''
            print(f"{f'[{wa},{wb}]':>12s} | {real_val:>+11.3f}{p_val:>7.3f} | {real_part:>+11.3f} | "
                  f"{real_ple:>+11.3f} | {real_int:>+11.3f} | {real_rand:>+9.3f}{p_rand:>7.3f}{star}", flush=True)
            print(f"{'':>12s}   (shuffle-text null: mean={gn_val.mean():+.3f}, 95%={np.percentile(gn_val,95):+.3f})", flush=True)
        print(flush=True)

    out = os.path.join(SCR, 'kato_plan1_valence.json')
    json.dump(dict(n_subjects=len(subs), windows=WINDOWS, nperm=NPERM, odor_abbr=ODOR_ABBR,
                   desc=DESC, text_val_vs_panel_ple=float(vr), s_val=s_val.tolist(),
                   grp_ple=grp_ple.tolist(), grp_int=grp_int.tolist(), results=results),
              open(out, 'w'), indent=2)
    print(f"[saved] {out}")
    print("\n[read] POSITIVE (weak but real EEG->text) requires: valTEXT rho ABOVE the shuffle-text null "
          "(val_p<.05), RAND acid NOT significant, and ideally survives partial-out-intensity and drop-Cyc. "
          "If valence only survives via intensity, the honest claim is INTENSITY-axis text alignment.")


if __name__ == '__main__':
    main()
