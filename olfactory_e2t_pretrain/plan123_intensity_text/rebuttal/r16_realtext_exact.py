"""
Camera-ready analysis r16 — the 733-phrase retrieval test against its exact shuffled-pairing floor
================================================================================================
`perfume_real_text_retrieval.py` holds out one Perf trial at a time, predicts its sentence
embedding, and retrieves its scent among the five scent centroids of that run, built from the 733
genuine human phrases. It compared Hit@1 with a shuffled text-to-scent floor estimated from 20
random pairings per run (`range(20)` in its main(); the NPERM = 2000 it declares is never used):
floor 0.177, p = .38 and .95.

With five scents per run there are only 5! = 120 pairings, so the floor and the permutation p can be
computed exactly. This script enumerates all 120 for each run with that script's own
`retrieve_acc`, unchanged. Published: Hit@1 0.160 over 300 held-out trials, exact floor 0.164,
exact per-run p = .32 and .68 (the share of the 120 pairings, the true one included, that score at
least the real Hit@1). The random-embedding gallery (0.157) is unchanged; it comes from
`perfume_real_text_retrieval.json`.

Perf is not redistributed (README, Data), so this script documents the procedure and cannot be
rerun without that dataset. Nothing in perfume_real_text_retrieval is modified; it is imported.
"""
import os, sys, json, itertools, warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from sentence_transformers import SentenceTransformer
import perfume_real_text_retrieval as M     # changes the working directory to $OLFEEG_ROOT on import


class Pairing:
    """Stands in for the generator `retrieve_acc` expects; always returns one fixed permutation."""
    def __init__(self, perm):
        self.perm = np.array(perm)

    def permutation(self, n):
        assert n == len(self.perm)
        return self.perm


def main():
    dsc = pd.read_csv(M.DESC)
    txt = M.scent_texts(dsc)
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E = np.stack([enc.encode(txt[i], normalize_embeddings=True).astype(np.float64).mean(0)
                  for i in range(len(M.SCENTS))])
    data = M.load_with_pos()
    print(f"[Rebuttal r16: 733-phrase exact floor] Perf | {len(dsc)} phrases | {len(data)} participants | "
          f"all 5! pairings per run\n", flush=True)

    res = {}
    for ri, run in enumerate(M.RUNS):
        real, tot = M.retrieve_acc(data, E, run)
        perms = list(itertools.permutations(range(len(run))))
        accs = np.array([M.retrieve_acc(data, E, run, Pairing(p), shuffle_text=True)[0] for p in perms])
        # the first pairing is the identity, i.e. the true one: it must reproduce the real score
        assert perms[0] == tuple(range(len(run))) and abs(accs[0] - real) < 1e-12
        p_exact = float(np.mean(accs >= real - 1e-12))
        res[f'run{ri + 1}'] = dict(scents=[str(M.SCENTS[i]) for i in run], real=float(real),
                                   n_trials=int(tot), floor_exact=float(accs.mean()), p_exact=p_exact,
                                   n_pairings=len(perms), null_hit1=accs.tolist())
        print(f"  run {ri + 1}: Hit@1 {real:.4f} over {tot} held-out trials | exact floor over "
              f"{len(perms)} pairings {accs.mean():.4f} (range {accs.min():.4f}-{accs.max():.4f}) | "
              f"exact p {p_exact:.4f}", flush=True)

    n = np.array([res[k]['n_trials'] for k in ('run1', 'run2')], float)
    real = float(np.dot(n, [res[k]['real'] for k in ('run1', 'run2')]) / n.sum())
    floor = float(np.dot(n, [res[k]['floor_exact'] for k in ('run1', 'run2')]) / n.sum())
    res['pooled'] = dict(real=real, floor_exact=floor, n_trials=int(n.sum()))
    print(f"\n  pooled over {int(n.sum())} held-out trials: Hit@1 {real:.4f}   exact floor {floor:.4f}")
    json.dump(res, open(os.path.join(OUT, 'r16_realtext_exact.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r16_realtext_exact.json")


if __name__ == '__main__':
    main()
