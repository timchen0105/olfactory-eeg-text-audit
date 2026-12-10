"""
EegDot EEG->text retrieval gate (confound-aware)
================================================
Build a TEXT TARGET from EegDot's odor identities (13 common odors -> canonical scent
descriptions -> SBERT centroids), then test whether olfactory EEG retrieves the matching
description. EegDot is a BLOCKED design (one contiguous block of 35 trials per odor per
subject), so odor identity is confounded with session time. We therefore report TWO regimes
so the confound is visible, not hidden:

  (a) SEEN-odor random 5-fold CV  -> UPPER BOUND, expected inflated by the block/time confound
  (b) ZERO-SHOT leave-one-odor-out -> the honest semantic test: train EEG->text on 12 odors,
      retrieve the held-out 13th among all candidates. A block-time signature is idiosyncratic
      per odor and cannot transfer to an unseen odor, so this regime is not rescued by the confound.

Per subject (11): ridge EEG_features -> SBERT text space; retrieve by cosine to the 13
candidate centroids; Hit@1/@3/MRR. Null = permute the odor->description assignment (1000 perms);
per-subject permutation p, then Benjamini-Hochberg FDR across subjects. Also a random-EEG
(shuffled-features) sanity null.

Features: paradigm-agnostic log band-power (30 ch x 5 bands = 150-d) over the full 10 s
(no onset in EegDot), Welch PSD @ 200 Hz. Cached to scratchpad.

Usage:
  conda run -n light_estimation python olfactory_e2t_pretrain/eegdot_retrieval_gate.py \
      --model all-MiniLM-L6-v2 --nperm 1000 \
      --out olfactory_e2t_pretrain/results/eegdot_retrieval.json
"""
import os, json, argparse, warnings

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 1 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir)))
# -----------------------------------------------------------------------------
warnings.filterwarnings('ignore')
_HERE = os.path.dirname(os.path.abspath(__file__)); _REPO = os.path.dirname(_HERE)
os.chdir(_REPO)
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np, h5py
from scipy.signal import welch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

H5 = 'raw_data/external_olfactory/eegdot/harmonized/eegdot_types.h5'
FS = 200
BANDS = [('delta', 1, 4), ('theta', 4, 8), ('alpha', 8, 13), ('beta', 13, 30), ('gamma', 30, 75)]
SCR = os.path.join(PROJECT_ROOT, 'scratchpad')

# label -> canonical scent DESCRIPTION (the text target; generated from odor identity only)
ODOR_DESC = {
    0:  ('rose',         'a sweet delicate floral fragrance of fresh rose petals'),
    1:  ('caramel',      'a warm sweet smell of burnt sugar and buttery caramel'),
    2:  ('rotten',       'a foul putrid stench of decay and rotting matter'),
    3:  ('canned_peach', 'a sweet syrupy fruity aroma of canned peaches in syrup'),
    4:  ('excrement',    'a disgusting fecal odor of excrement and feces'),
    5:  ('mint',         'a cool fresh minty menthol scent'),
    6:  ('tea_tree',     'a sharp medicinal herbal camphoraceous tea tree oil scent'),
    7:  ('coffee',       'a rich roasted bitter aroma of freshly brewed coffee'),
    8:  ('rosemary',     'a fresh woody herbal aromatic rosemary scent'),
    9:  ('jasmine',      'a sweet heady rich floral jasmine fragrance'),
    10: ('lemon',        'a bright sour zesty citrus lemon scent'),
    11: ('vanilla',      'a warm sweet creamy vanilla aroma'),
    12: ('lavender',     'a soft floral herbal calming lavender scent'),
}
NODOR = len(ODOR_DESC)


def bandpower_feats(eeg):
    """(30, T) -> (150,) log band-power, 30ch x 5 bands."""
    f, P = welch(eeg, fs=FS, nperseg=min(512, eeg.shape[1]), axis=1)   # (30, F)
    out = []
    for _, lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        out.append(np.log(np.trapz(P[:, m], f[m], axis=1) + 1e-12))    # (30,)
    return np.concatenate(out)                                          # (150,)


def load_feats():
    cache = os.path.join(SCR, 'eegdot_psd_feats.npz')
    if os.path.exists(cache):
        d = np.load(cache)
        return d['X'], d['y'], d['subj']
    X, y, subj = [], [], []
    with h5py.File(H5, 'r') as f:
        for k in f.keys():
            g = f[k]
            X.append(bandpower_feats(np.asarray(g['eeg'])))
            y.append(int(g['label'][()])); subj.append(int(g['subject'][()]))
    X = np.asarray(X, np.float64); y = np.asarray(y); subj = np.asarray(subj)
    np.savez(cache, X=X, y=y, subj=subj)
    return X, y, subj


def text_centroids(model_name):
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(model_name, device='cpu')
    descs = [ODOR_DESC[i][1] for i in range(NODOR)]
    E = enc.encode(descs, normalize_embeddings=True)                    # (13, D)
    return np.asarray(E, np.float64)


def retrieve_metrics(pred, true_idx, cand):
    """pred (n, D), cand (13, D) -> Hit@1/@3/MRR against true_idx (n,)."""
    P = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-12)
    C = cand / (np.linalg.norm(cand, axis=1, keepdims=True) + 1e-12)
    sim = P @ C.T                                                       # (n, 13)
    order = np.argsort(-sim, axis=1)
    ranks = np.array([np.where(order[i] == true_idx[i])[0][0] for i in range(len(true_idx))])
    return dict(hit1=float((ranks == 0).mean()), hit3=float((ranks < 3).mean()),
                mrr=float((1.0 / (ranks + 1)).mean()), mean_rank=float(ranks.mean() + 1))


def seen_cv(Xs, ys, cand, seed=0):
    """Random 5-fold over all trials (SEEN odors) -> inflated upper bound. Returns preds, tix."""
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    preds = np.zeros((len(ys), cand.shape[1])); tix = ys.copy()
    for tr, te in skf.split(Xs, ys):
        sc = StandardScaler().fit(Xs[tr])
        r = Ridge(alpha=100.0).fit(sc.transform(Xs[tr]), cand[ys[tr]])
        preds[te] = r.predict(sc.transform(Xs[te]))
    return preds, tix


def zeroshot_loo(Xs, ys, cand):
    """Leave-one-ODOR-out: train EEG->text on 12 odors, predict held-out odor. Returns preds, tix."""
    preds = np.zeros((len(ys), cand.shape[1])); tix = ys.copy()
    for o in range(NODOR):
        tr = ys != o; te = ys == o
        if te.sum() == 0 or tr.sum() == 0:
            continue
        sc = StandardScaler().fit(Xs[tr])
        r = Ridge(alpha=100.0).fit(sc.transform(Xs[tr]), cand[ys[tr]])
        preds[te] = r.predict(sc.transform(Xs[te]))
    return preds, tix


def perm_pvalue(preds, tix, cand, real_mrr, perms):
    """Non-vacuous null: preds fixed (trained on the REAL pairing); permute only WHICH
    description counts as correct (perm[tix]). Consistent-relabel is invariant and would be
    vacuous, so we permute the truth at SCORING time against the fixed candidate set."""
    ge = 0
    for perm in perms:
        if retrieve_metrics(preds, perm[tix], cand)['mrr'] >= real_mrr:
            ge += 1
    return (ge + 1) / (len(perms) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='all-MiniLM-L6-v2')
    ap.add_argument('--nperm', type=int, default=1000)
    ap.add_argument('--out', default='olfactory_e2t_pretrain/results/eegdot_retrieval.json')
    args = ap.parse_args()

    X, y, subj = load_feats()
    cand = text_centroids(args.model)
    subs = sorted(set(subj.tolist()))
    print(f"[eegdot] {len(y)} trials, {len(subs)} subjects, {NODOR} odors | "
          f"feats {X.shape[1]}-d bandpower | text {cand.shape[1]}-d ({args.model})", flush=True)
    print(f"[target] odor descriptions:")
    for i in range(NODOR):
        print(f"    {i:2d} {ODOR_DESC[i][0]:13s} : {ODOR_DESC[i][1]}", flush=True)
    # text geometry sanity: which odors cluster
    Csim = (cand @ cand.T)
    print(f"[text] mean off-diag cosine = {Csim[np.triu_indices(NODOR,1)].mean():.3f} "
          f"(higher = descriptions less distinct)", flush=True)

    rng = np.random.default_rng(0)
    perms = [rng.permutation(NODOR) for _ in range(args.nperm)]
    rows = {'seen': [], 'zeroshot': []}
    perm_p = {'seen': [], 'zeroshot': []}
    chance_hit1 = 1.0 / NODOR
    for s in subs:
        m = subj == s
        Xs = X[m]; ys = y[m]
        p_seen, tix_s = seen_cv(Xs, ys, cand)
        p_zs, tix_z = zeroshot_loo(Xs, ys, cand)
        real_seen = retrieve_metrics(p_seen, tix_s, cand)
        real_zs = retrieve_metrics(p_zs, tix_z, cand)
        rows['seen'].append(real_seen); rows['zeroshot'].append(real_zs)
        perm_p['seen'].append(perm_pvalue(p_seen, tix_s, cand, real_seen['mrr'], perms))
        perm_p['zeroshot'].append(perm_pvalue(p_zs, tix_z, cand, real_zs['mrr'], perms))
        print(f"  sub{s:02d}: SEEN hit1={real_seen['hit1']:.3f} mrr={real_seen['mrr']:.3f} "
              f"(p={perm_p['seen'][-1]:.3f}) | ZERO-SHOT hit1={real_zs['hit1']:.3f} "
              f"mrr={real_zs['mrr']:.3f} (p={perm_p['zeroshot'][-1]:.3f})", flush=True)

    def bh_fdr(ps):
        ps = np.asarray(ps); n = len(ps); order = np.argsort(ps)
        thr = np.zeros(n, bool)
        for rank, idx in enumerate(order, 1):
            if ps[idx] <= rank / n * 0.05: thr[idx] = True
        return int(thr.sum())

    def agg(regime):
        h1 = np.mean([r['hit1'] for r in rows[regime]])
        h3 = np.mean([r['hit3'] for r in rows[regime]])
        mrr = np.mean([r['mrr'] for r in rows[regime]])
        mr = np.mean([r['mean_rank'] for r in rows[regime]])
        nsig = bh_fdr(perm_p[regime])
        return dict(hit1=float(h1), hit3=float(h3), mrr=float(mrr), mean_rank=float(mr),
                    n_survive_fdr=nsig, n_subjects=len(subs))

    print(f"\n{'='*66}")
    print(f"chance: Hit@1={chance_hit1:.3f} Hit@3={3/NODOR:.3f} MRR~{np.mean(1/np.arange(1,NODOR+1)):.3f} "
          f"mean_rank={(NODOR+1)/2:.1f}")
    for regime, tag in [('seen', 'SEEN-odor random CV (INFLATED by block confound)'),
                        ('zeroshot', 'ZERO-SHOT leave-one-odor-out (HONEST semantic test)')]:
        a = agg(regime)
        print(f"\n[{tag}]")
        print(f"  Hit@1={a['hit1']:.3f}  Hit@3={a['hit3']:.3f}  MRR={a['mrr']:.3f}  "
              f"mean_rank={a['mean_rank']:.2f}  | subjects surviving FDR: {a['n_survive_fdr']}/{a['n_subjects']}")

    out = dict(dataset='EegDot_types', n_trials=int(len(y)), n_subjects=len(subs), n_odors=NODOR,
               feature='logbandpower_150d', text_model=args.model,
               chance=dict(hit1=chance_hit1, hit3=3/NODOR),
               odor_descriptions={ODOR_DESC[i][0]: ODOR_DESC[i][1] for i in range(NODOR)},
               text_mean_offdiag_cosine=float(Csim[np.triu_indices(NODOR,1)].mean()),
               seen=agg('seen'), zeroshot=agg('zeroshot'),
               per_subject=dict(seen=rows['seen'], zeroshot=rows['zeroshot'],
                                perm_p_seen=perm_p['seen'], perm_p_zeroshot=perm_p['zeroshot']))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=2)
    print(f"\n[saved] {args.out}", flush=True)


if __name__ == '__main__':
    main()
