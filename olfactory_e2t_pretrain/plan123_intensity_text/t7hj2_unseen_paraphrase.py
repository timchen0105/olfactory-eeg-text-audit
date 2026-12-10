"""
PLAN A — OPEN-VOCABULARY READOUT: retrieve intensity descriptions the model NEVER saw in training.
==================================================================================================
Why this is the one test that can make text matter. On a 1-D ordinal target, any ordered code is
mathematically sufficient — which is exactly what we measured (a plain integer 0..6 matches a 384-d
SBERT embedding everywhere). So the task itself has to demand something only language provides.
Swapping the phrase inventory AT TEST TIME does that: train the EEG->embedding map on one set of
intensity phrases, then retrieve against a DISJOINT set of never-seen wordings. A random 7-vector
code cannot be scored here at all — there is no way to place an unseen sentence in an arbitrary
code — so this is a regime where the embedding is doing work no code substitute can do.

⚠️ THE BASELINE THAT COULD DEFEAT THE CLAIM (included deliberately — a reviewer will ask):
`ordinal_hand`. Predict the rung with the plain integer model, then index into the new ladder using
a HUMAN-SUPPLIED ordering of the new phrases. That works too. So the honest claim is NOT "only text
can do this" but "text does it WITHOUT human re-annotation of the new inventory" — automatic
open-vocabulary readout. If ordinal_hand matches text, that is the finding, and it is still a real
functional contribution (it scales to inventories nobody has ordered by hand; cf. the large-gallery
plan). If text BEATS ordinal_hand, the embedding is adding genuine semantic placement.

Design: TRAIN ladder = the audited 7 phrases. TEST ladders = two disjoint rewordings (plain
paraphrase; colloquial/figurative), chosen for minimal lexical overlap with the training set.
Controls: (1) SHUFFLED test ladder (permute phrase<->rung) must break; (2) shuffled-rating null;
(3) same-ladder retrieval as the ceiling reference; (4) SBERT-only cross-ladder sanity — does the
embedding by itself order the unseen ladder correctly? that is the enabling condition and is a
property of the text encoder, not of EEG; (5) collapse check on the retrieved-rung histogram.
Scored with the repaired ordinal metrics from Plan C (SKILL / MACRO-MAE) alongside Spearman rho.
Regimes cv / detrend / zs / zs_detrend. Features = audited 24-d whole-trial band-power.

HONEST SCOPE: a positive here shows text is necessary for the INTERFACE (open-vocabulary readout
without re-annotation). It does NOT show the brain encodes linguistic structure — the earlier
random-code and plain-integer controls already ruled that out, and that conclusion stands.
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
from t7hj2_intensity_text import load, feats_bp, quantize, retrieve_levels, LADDER, NRUNG, _resid
from t7hj2_timefreq_features import CODEMAP, D
from scipy.stats import spearmanr, ttest_rel, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

ALPHA = 100.0
NNULL = 10
REGIMES = ['cv', 'detrend', 'zs', 'zs_detrend']
MID = (NRUNG - 1) / 2.0

TRAIN_LADDER = LADDER                                   # the audited 7 phrases
TEST_LADDERS = {
    'paraphrase': [
        "I cannot sense anything in the air",
        "there is the merest hint of something",
        "the scent is slight and easily missed",
        "an average, middling aroma",
        "the aroma is plainly present",
        "a powerful, pronounced odour",
        "the fragrance is overwhelming and hard to bear",
    ],
    'colloquial': [
        "nothing at all, like breathing clean air",
        "just a whisper of something, almost imaginary",
        "you have to concentrate to catch it",
        "it is there, neither soft nor sharp",
        "easy to pick up without trying",
        "it fills the whole room",
        "it hits you in the face and lingers",
    ],
}


def _fp(Ftr, Ttr, Fte):
    sc = StandardScaler().fit(Ftr)
    return Ridge(alpha=ALPHA).fit(sc.transform(Ftr), Ttr).predict(sc.transform(Fte))


def metrics(pred_rung, true_rung):
    mae = np.abs(pred_rung - true_rung).mean()
    mid = np.abs(MID - true_rung).mean()
    macro = np.nanmean([np.abs(pred_rung[true_rung == k] - k).mean()
                        for k in range(NRUNG) if (true_rung == k).sum() > 0])
    return dict(rho=float(spearmanr(pred_rung, true_rung).correlation),
                skill=float(1 - mae / (mid + 1e-12)), macro=float(macro),
                nuniq=int(len(np.unique(pred_rung))))


def one_pass(F, r, od, E_train, GAL, regime):
    """Train on E_train; retrieve against every gallery in GAL. GAL[name] = embedding matrix or
    None for the integer+hand-ordering baseline. Returns {name: metrics}."""
    dim = E_train.shape[1]
    def fit_block(trn, te):
        b = quantize(r[trn])
        P = np.atleast_2d(_fp(F[trn], E_train[b], F[te])).reshape(te.sum() if te.dtype == bool else len(te), dim)
        s = _fp(F[trn], b.astype(float), F[te])          # integer model, for the hand-order baseline
        return P, np.asarray(s).ravel()
    if regime.startswith('zs'):
        acc = {k: [] for k in GAL}; tru = []
        for H in (0, 1, 2):
            te = od == H
            trn = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)
            if te.sum() < 8 or trn.sum() < 20:
                continue
            P, s = fit_block(trn, te)
            for name, E in GAL.items():
                acc[name].append(np.clip(np.rint(s), 0, NRUNG - 1) if E is None
                                 else retrieve_levels(P, E))
            tru.append(quantize(r[te]))
        if len(tru) < 2:
            return None
        return {n: metrics(np.concatenate(v), np.concatenate(tru)) for n, v in acc.items()}
    n = len(r); P = np.zeros((n, dim)); s = np.zeros(n)
    for trn, te in KFold(5, shuffle=True, random_state=0).split(F):
        Pb, sb = fit_block(trn, te)
        P[te] = Pb; s[te] = sb
    b = quantize(r)
    return {n_: metrics(np.clip(np.rint(s), 0, NRUNG - 1) if E is None else retrieve_levels(P, E), b)
            for n_, E in GAL.items()}


def run_subject(p, E_train, GAL):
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
    rng = np.random.default_rng(1234 + sid)
    out = {}
    for regime in REGIMES:
        Fx, rx = F, r
        if regime.endswith('detrend'):
            Fx = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])])
            rx = _resid(r, idx)
        real = one_pass(Fx, rx, od, E_train, GAL, regime)
        if real is None:
            continue
        nulls = [one_pass(Fx, rng.permutation(rx), od, E_train, GAL, regime) for _ in range(NNULL)]
        nulls = [x for x in nulls if x]
        for name in GAL:
            out[f'{name}|{regime}'] = dict(
                real[name], **{f'null_{k}': float(np.nanmean([x[name][k] for x in nulls]))
                               for k in ('rho', 'skill', 'macro')})
    return sid, out


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_train = enc.encode(TRAIN_LADDER, normalize_embeddings=True).astype(np.float64)
    GAL = {'SEEN_train_ladder': E_train, 'ordinal_hand': None}
    rng0 = np.random.default_rng(7)
    print(f"[Plan A — open-vocabulary readout] {len(subs)} subject files | {NNULL} shuffles/cell\n")
    print("SBERT-ONLY SANITY (enabling condition, no EEG involved): for each unseen ladder, does the")
    print("encoder by itself place rung k nearest to training rung k?")
    ax_tr = E_train[-1] - E_train[0]; ax_tr /= np.linalg.norm(ax_tr)
    for name, phrases in TEST_LADDERS.items():
        E = enc.encode(phrases, normalize_embeddings=True).astype(np.float64)
        GAL[name] = E
        perm = rng0.permutation(NRUNG)
        GAL[f'{name}_SHUF'] = E[perm]                     # control: order destroyed
        nn = (E @ E_train.T).argmax(1)                    # nearest TRAIN rung for each TEST phrase
        coord = E @ ax_tr
        sp = spearmanr(coord, np.arange(NRUNG)).correlation
        lex = [len(set(phrases[k].lower().split()) & set(TRAIN_LADDER[k].lower().split()))
               for k in range(NRUNG)]
        print(f"  {name:12s} nearest-train-rung per rung = {list(nn)}  (ideal 0..6, "
              f"exact {int((nn == np.arange(NRUNG)).sum())}/7)")
        print(f"  {'':12s} coordinate on TRAIN axis is monotone with rung: Spearman {sp:+.3f}; "
              f"shared words per rung = {lex}")

    R = Parallel(n_jobs=16, verbose=5)(delayed(run_subject)(p, E_train, GAL) for p in subs)
    R = [(s, d) for s, d in R if d]
    SID = [s for s, _ in R]; RES = {s: d for s, d in R}
    print(f"\n  usable subjects: {len(SID)}")

    def gc(key, f):
        v = np.array([RES[s][key][f] for s in SID if key in RES[s]], float)
        return v[np.isfinite(v)]

    order = ['SEEN_train_ladder', 'ordinal_hand'] + \
            [k for n in TEST_LADDERS for k in (n, f'{n}_SHUF')]
    summary = {}
    for regime in REGIMES:
        print("\n" + "=" * 104)
        print(f"  regime = {regime}"
              f"{'   (zero-shot to an unseen ODORANT, within-held scoring)' if regime.startswith('zs') else ''}")
        print("=" * 104)
        print(f"{'gallery':22s}{'rho':>8s}{'null':>8s}{'p':>8s}{'SKILL':>9s}{'null':>8s}"
              f"{'MACRO':>8s}{'null':>8s}{'#rungs used':>13s}")
        for name in order:
            k = f'{name}|{regime}'
            if not any(k in RES[s] for s in SID):
                continue
            v = gc(k, 'rho'); nv = gc(k, 'null_rho')
            sk = gc(k, 'skill'); nsk = gc(k, 'null_skill')
            ma = gc(k, 'macro'); nma = gc(k, 'null_macro')
            nu = gc(k, 'nuniq')
            p = ttest_rel(v, nv).pvalue if len(v) == len(nv) else np.nan
            tag = ''
            if name == 'SEEN_train_ladder': tag = '  <- ceiling (seen phrases)'
            if name == 'ordinal_hand':      tag = '  <- integer + HUMAN ordering'
            if name.endswith('_SHUF'):      tag = '  <- must break'
            print(f"{name:22s}{v.mean():>+8.3f}{nv.mean():>+8.3f}{p:>8.4f}{sk.mean():>+9.3f}"
                  f"{nsk.mean():>+8.3f}{ma.mean():>8.3f}{nma.mean():>8.3f}{nu.mean():>13.1f}{tag}")
            summary.setdefault(regime, {})[name] = dict(
                rho=float(v.mean()), null_rho=float(nv.mean()), p=float(p),
                skill=float(sk.mean()), macro=float(ma.mean()), n_rungs_used=float(nu.mean()))
        for n in TEST_LADDERS:
            t = gc(f'{n}|{regime}', 'rho'); h = gc(f'ordinal_hand|{regime}', 'rho')
            if len(t) == len(h):
                pp = ttest_rel(t, h).pvalue
                verdict = ('text BEATS hand-ordering' if t.mean() > h.mean() and pp < .05
                           else ('text leads (ns)' if t.mean() > h.mean() else 'hand-ordering >= text'))
                print(f"    {n} vs ordinal_hand: {t.mean():+.3f} vs {h.mean():+.3f}, p={pp:.4f} -> {verdict}")

    json.dump(dict(n_subjects=len(SID), nnull=NNULL, train_ladder=TRAIN_LADDER,
                   test_ladders=TEST_LADDERS, summary=summary),
              open(os.path.join(SCR, 't7hj2_unseen_paraphrase.json'), 'w'), indent=2)
    print(f"\n[saved] t7hj2_unseen_paraphrase.json")
    print("[read] POSITIVE = unseen-ladder rho above its shuffled-rating null AND the _SHUF control "
          "broken AND more than ~2 rungs actually used (no collapse). Then compare with ordinal_hand: "
          "if text only MATCHES it, the honest contribution is 'automatic open-vocabulary readout, no "
          "human re-ordering needed'; if text BEATS it, the embedding adds real semantic placement. "
          "Either way a random code cannot be scored in this regime at all — that is the point.")


if __name__ == '__main__':
    main()
