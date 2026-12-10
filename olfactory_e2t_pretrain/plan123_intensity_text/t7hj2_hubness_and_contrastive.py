"""
PLAN F — attack the RETRIEVAL COLLAPSE directly.  F0 = hubness correction, F1 = contrastive head.
=================================================================================================
What we are fixing. Plan A (retrieve against an unseen phrase inventory) collapsed: predictions
used only 1.0-1.9 of 7 rungs, the colloquial gallery emitted a single constant rung (MACRO-MAE
exactly 3.000 = the signature of always answering an extreme), and the shuffled-ladder control
scored the same. Diagnosis: ridge shrinks the predicted embedding toward the training centroid, so
whichever unseen phrase happens to lie nearest that centroid wins every trial. That is textbook
HUBNESS in cross-inventory retrieval, and it is a mechanism problem, not necessarily an evidence
problem — so it deserves the standard fixes before we conclude anything.

F0 — HUBNESS-CORRECTED RETRIEVAL (fixes the scoring rule, model unchanged):
  raw       : plain cosine argmax (what collapsed)
  center    : subtract the mean predicted embedding ("all-but-the-mean", the standard first fix)
  csls      : Cross-domain Similarity Local Scaling — penalises gallery items that are everyone's
              nearest neighbour, i.e. penalises hubs explicitly
  sinkhorn  : entropic optimal transport with UNIFORM marginals over rungs — makes collapse
              impossible by construction while still using the full gallery geometry
  bal_axis  : project on the gallery's own endpoint axis, then assign balanced quantiles
              (the crudest anti-collapse fix; shows the ceiling of "just spread the outputs")

F1 — CONTRASTIVE HEAD (fixes the model, scoring unchanged):
  Ridge regresses onto the embedding and therefore shrinks toward the mean — the very thing that
  causes the hub. InfoNCE instead requires the prediction to be closer to the CORRECT phrase than
  to the other six, which directly penalises sitting at the centroid. To keep this trainable at
  ~120 trials/subject the head is LOW-RANK: an orthonormal basis U is taken from the TRAIN ladder
  (rank<=7, test galleries are never used to build it), and we learn V: R^24 -> R^rank, i.e. ~168
  parameters — the same order as ridge. The ONLY difference from the ridge arm is the loss, so any
  gap is attributable to the objective, not to capacity.

Both arms are evaluated on: the SEEN train ladder (reference), the two UNSEEN paraphrase galleries,
and their rung-shuffled controls, under cv / detrend / zs / zs_detrend, each with a shuffled-rating
null. #rungs-used is reported everywhere — a method that scores well while using 1 rung is broken,
not good. Honest ceiling note: the information is 1-D ordinal, so even a perfect fix can at best
reach the plain-integer + human-ordering baseline (rho ~ +0.066..0.083). The question F answers is
whether the TEXT route can be made to work AT ALL, not whether it can win.
"""
import os, glob, json, warnings, numpy as np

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
import sys
SCR = SCRIPT_DIR
sys.path.insert(0, SCR)
import torch
torch.set_num_threads(1)
from t7hj2_intensity_text import load, feats_bp, quantize, LADDER, NRUNG, _resid
from t7hj2_timefreq_features import CODEMAP, D
from t7hj2_unseen_paraphrase import TEST_LADDERS
from scipy.stats import spearmanr, ttest_rel
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

ALPHA = 100.0
NNULL = 10
REGIMES = ['cv', 'detrend', 'zs', 'zs_detrend']
METHODS = ['raw', 'center', 'csls', 'sinkhorn', 'bal_axis']
MID = (NRUNG - 1) / 2.0
TAU = 0.07
EPOCHS = 400
LR = 0.05
WD = 1e-3


# ------------------------------------------------------------------ retrieval variants (F0)
def _cos(A, B):
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return An @ Bn.T


def _sinkhorn(S, tau=0.05, iters=200):
    """Entropic OT with uniform marginals over rungs -> collapse is impossible by construction."""
    n, k = S.shape
    K = np.exp((S - S.max()) / tau)
    a = np.full(n, 1.0 / n); b = np.full(k, 1.0 / k)
    u = np.ones(n); v = np.ones(k)
    for _ in range(iters):
        u = a / (K @ v + 1e-300)
        v = b / (K.T @ u + 1e-300)
    return (u[:, None] * K) * v[None, :]


def retrieve(P, E, method):
    S = _cos(P, E)
    if method == 'raw':
        return S.argmax(1)
    if method == 'center':
        return _cos(P - P.mean(0, keepdims=True), E - E.mean(0, keepdims=True)).argmax(1)
    if method == 'csls':
        kk = min(10, max(2, S.shape[0] // 5))
        rE = np.sort(S, axis=0)[-kk:, :].mean(0)                      # hubness of each gallery item
        rP = np.sort(S, axis=1)[:, -min(3, S.shape[1]):].mean(1)      # local density of each prediction
        return (2 * S - rE[None, :] - rP[:, None]).argmax(1)
    if method == 'sinkhorn':
        return _sinkhorn(S).argmax(1)
    if method == 'bal_axis':
        s = S[:, -1] - S[:, 0]
        order = np.argsort(np.argsort(s))
        return np.floor(order / len(s) * NRUNG).astype(int).clip(0, NRUNG - 1)
    raise ValueError(method)


def metrics(pred, true):
    mae = np.abs(pred - true).mean(); mid = np.abs(MID - true).mean()
    return dict(rho=float(spearmanr(pred, true).correlation),
                skill=float(1 - mae / (mid + 1e-12)),
                nuniq=int(len(np.unique(pred))))


# ------------------------------------------------------------------ contrastive head (F1)
def fit_contrastive(Xtr, ytr, G, rank):
    """InfoNCE: logits = cos(Vx, G_k)/TAU. G = train prototypes already projected to the basis."""
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    Gt = torch.tensor(G, dtype=torch.float32)
    Gt = Gt / (Gt.norm(dim=1, keepdim=True) + 1e-12)
    V = torch.nn.Linear(Xtr.shape[1], rank, bias=True)
    opt = torch.optim.AdamW(V.parameters(), lr=LR, weight_decay=WD)
    for _ in range(EPOCHS):
        opt.zero_grad()
        p = V(Xt)
        p = p / (p.norm(dim=1, keepdim=True) + 1e-12)
        loss = torch.nn.functional.cross_entropy(p @ Gt.T / TAU, yt)
        loss.backward(); opt.step()
    return V


def predict_head(V, Xte):
    with torch.no_grad():
        return V(torch.tensor(Xte, dtype=torch.float32)).numpy()


# ------------------------------------------------------------------ per-subject
def run_subject(p, Gtr, GALS, rank):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs = load(p)
    F = feats_bp(trials, fs)
    r = ti[:, 2].astype(float); idx = ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1)
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return sid, None
    o = np.argsort(idx[ok])
    F, r, idx, od = F[ok][o], r[ok][o], idx[ok][o], od[ok][o]
    rng = np.random.default_rng(4321 + sid)
    out = {}

    def run(Fx, rx, zs):
        """Return per-arm per-gallery per-method concatenated predictions + true rungs."""
        acc = {a: {g: {m: [] for m in METHODS} for g in GALS} for a in ('ridge', 'contrast')}
        tru = []
        splits = ([(np.isin(od, [o_ for o_ in (0, 1, 2) if o_ != H]) | (od == 3), od == H)
                   for H in (0, 1, 2)] if zs
                  else [(np.isin(np.arange(len(rx)), tr), np.isin(np.arange(len(rx)), te))
                        for tr, te in KFold(5, shuffle=True, random_state=0).split(Fx)])
        for trn, te in splits:
            if te.sum() < 5 or trn.sum() < 20:
                continue
            b = quantize(rx[trn])
            sc = StandardScaler().fit(Fx[trn])
            Xtr, Xte = sc.transform(Fx[trn]), sc.transform(Fx[te])
            # --- ridge arm, in the SAME low-rank basis so capacity matches
            Pr = Ridge(alpha=ALPHA).fit(Xtr, Gtr[b]).predict(Xte)
            # --- contrastive arm
            V = fit_contrastive(Xtr, b, Gtr, rank)
            Pc = predict_head(V, Xte)
            for arm, P in (('ridge', Pr), ('contrast', Pc)):
                for gname, Gg in GALS.items():
                    for m in METHODS:
                        acc[arm][gname][m].append(retrieve(P, Gg, m))
            tru.append(quantize(rx[te]))
        if len(tru) < 2:
            return None, None
        return acc, np.concatenate(tru)

    for regime in REGIMES:
        Fx, rx = F, r
        if regime.endswith('detrend'):
            Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
            rx = _resid(r, idx)
        zs = regime.startswith('zs')
        acc, tru = run(Fx, rx, zs)
        if acc is None:
            continue
        nulls = []
        for _ in range(NNULL):
            a2, t2 = run(Fx, rng.permutation(rx), zs)
            if a2 is not None:
                nulls.append((a2, t2))
        for arm in acc:
            for g in GALS:
                for m in METHODS:
                    real = metrics(np.concatenate(acc[arm][g][m]), tru)
                    nr = float(np.nanmean([metrics(np.concatenate(a2[arm][g][m]), t2)['rho']
                                           for a2, t2 in nulls])) if nulls else np.nan
                    out[f'{arm}|{g}|{m}|{regime}'] = dict(real, null_rho=nr)
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_train = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    # orthonormal basis of the TRAIN ladder only (test galleries never used to build it)
    Uf, sv, _ = np.linalg.svd(E_train.T, full_matrices=False)
    rank = int((sv > 1e-8).sum()); U = Uf[:, :rank]                       # 384 x rank
    Gtr = E_train @ U                                                     # 7 x rank
    rng0 = np.random.default_rng(7)
    GALS = {'SEEN_train': Gtr}
    for name, phrases in TEST_LADDERS.items():
        Eg = enc.encode(phrases, normalize_embeddings=True).astype(np.float64) @ U
        GALS[name] = Eg
        GALS[f'{name}_SHUF'] = Eg[rng0.permutation(NRUNG)]
    print(f"[Plan F — hubness + contrastive] {len(subs)} subject files | train-ladder basis rank={rank} "
          f"| {len(METHODS)} retrieval rules | {NNULL} shuffles/cell")
    print(f"  contrastive head: Linear(24 -> {rank}) = {24*rank+rank} params, InfoNCE tau={TAU}, "
          f"{EPOCHS} epochs, AdamW wd={WD}; ridge arm uses the SAME basis so only the LOSS differs\n",
          flush=True)

    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, Gtr, GALS, rank) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    print(f"\n  usable subjects: {len(SID)}")

    def gc(k, f):
        v = np.array([RES[s][k][f] for s in SID if k in RES[s]], float)
        return v[np.isfinite(v)]

    summary = {}
    for regime in REGIMES:
        print("\n" + "=" * 112)
        print(f"  regime = {regime}"
              f"{'   (zero-shot to an unseen ODORANT)' if regime.startswith('zs') else ''}"
              f"     [rho / #rungs-used ;  a method using ~1 rung is COLLAPSED, not good]")
        print("=" * 112)
        header = f"{'arm':10s}{'gallery':18s}" + "".join(f"{m:>18s}" for m in METHODS)
        print(header)
        for arm in ('ridge', 'contrast'):
            for g in GALS:
                cells = []
                for m in METHODS:
                    k = f'{arm}|{g}|{m}|{regime}'
                    v = gc(k, 'rho'); nu = gc(k, 'nuniq'); nl = gc(k, 'null_rho')
                    if len(v) == 0:
                        cells.append(f"{'--':>18s}"); continue
                    star = '*' if (len(v) == len(nl) and ttest_rel(v, nl).pvalue < .05
                                   and v.mean() > nl.mean()) else ' '
                    cells.append(f"{v.mean():>+11.3f}/{nu.mean():>4.1f}{star}")
                    summary.setdefault(regime, {})[f'{arm}|{g}|{m}'] = dict(
                        rho=float(v.mean()), null=float(nl.mean()) if len(nl) else None,
                        nuniq=float(nu.mean()))
                print(f"{arm:10s}{g:18s}" + "".join(cells))
        print("  (* = above its own shuffled-rating null at p<.05)")

    print("\n" + "=" * 112)
    print("  HEADLINE COMPARISON — unseen galleries, best anti-collapse rule (sinkhorn), vs the")
    print("  plain-integer + human-ordering baseline from Plan A (rho +0.083/+0.071/+0.070/+0.066)")
    print("=" * 112)
    HAND = {'cv': 0.083, 'detrend': 0.071, 'zs': 0.070, 'zs_detrend': 0.066}
    print(f"{'regime':13s}{'arm':10s}{'paraphrase':>14s}{'colloquial':>14s}{'SHUF(para)':>14s}"
          f"{'SEEN':>10s}{'ordinal_hand':>14s}")
    for regime in REGIMES:
        for arm in ('ridge', 'contrast'):
            def q(g):
                v = gc(f'{arm}|{g}|sinkhorn|{regime}', 'rho')
                return v.mean() if len(v) else np.nan
            print(f"{regime:13s}{arm:10s}{q('paraphrase'):>+14.3f}{q('colloquial'):>+14.3f}"
                  f"{q('paraphrase_SHUF'):>+14.3f}{q('SEEN_train'):>+10.3f}"
                  f"{HAND[regime]:>+14.3f}")

    json.dump(dict(n_subjects=len(SID), rank=rank, tau=TAU, epochs=EPOCHS, methods=METHODS,
                   summary=summary), open(os.path.join(SCR, 't7hj2_hubness_contrastive.json'), 'w'),
              indent=2)
    print(f"\n[saved] t7hj2_hubness_contrastive.json")
    print("[read] A real fix requires ALL of: unseen-gallery rho above its shuffled-rating null, the "
          "_SHUF gallery broken, and >2 rungs actually used. sinkhorn/bal_axis force rung usage up, so "
          "for THOSE rules the _SHUF control is the decisive one — if a shuffled ladder scores the same, "
          "the rule is manufacturing spread, not recovering text. Ceiling is ordinal_hand, not above it.")


if __name__ == '__main__':
    main()
