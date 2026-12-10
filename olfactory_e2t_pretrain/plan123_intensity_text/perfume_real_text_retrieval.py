"""
Can EEG retrieve the REAL human free-text description? (the 733 phrases, tested as TEXT at last)
===============================================================================================
`data/scent_description_en.csv` holds 733 genuine human phrases about the 10 perfumes (with an
occurrence count; 642 of the 733 were said once). It is the only real free-text we have. Two
earlier uses of it were NOT tests of text:

  * `perfume_multitarget_averaging.py` collapses all 733 into ONE centroid per scent and then
    projects those 10 centroids onto a hand-built pleasantness axis and an intensity axis. The
    target is therefore two scalars, not language.
  * `perfume_all_text_targets.py` declares `DESC_ZH` at line 55 and never reads it.

And `outputs/training_descriptions.csv` -- which I previously mistook for subject-authored text --
is synthetic: the notebook that made it does `groupby('scent_id')` and then joins a random 2-5
element subset of that scent's phrase pool, seeding the RNG with the subject number.

So the honest position is that the real free-text has never been used as a retrieval target.
This script does that, with an estimator that CAN succeed:

  WHY NOT LEAVE-ONE-SCENT-OUT. The withdrawn arms used a leave-one-scent-out response matrix whose
  diagonal is zero, so the prediction is a weighted sum of the OTHER scents' embeddings and the
  correct answer is outside the span. An oracle decoder scores at the floor there; it cannot
  demonstrate absence.

  WHAT WE DO INSTEAD -- LEAVE-ONE-TRIAL-OUT WITHIN RUN. Perfume is HALF-BLOCKED, not blocked per
  scent: the 30 trials split into two halves of 5 scents x 3 repetitions, interleaved WITHIN a half
  (e.g. No.22 at trials 0, 9, 12) but each scent confined to one half, so mean acquisition position
  is ~7 for the first five scents and ~22 for the last five. Scent identity is therefore collinear
  with acquisition HALF, not with position inside a half; we work inside a single half of 15 trials,
  where position varies
  little. Hold out one trial, train ridge on the other 14, predict its sentence embedding, and
  retrieve among that run's 5 scent centroids. The correct scent is in the gallery and the model
  has seen its other trials, so a real signal can be found. Nominal chance is 1/5 = 0.20, but we
  report the MEASURED floor from shuffling the text-to-scent assignment, because nominal chance
  has been wrong by 25x elsewhere in this project.

CONTROLS: shuffled text-to-scent pairing (the honest floor), and a random-embedding gallery
(if that also scores at the real value, the read-out is measuring nothing).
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from perfume_intensity_text import SCENTS
from perfume_cvcr import load_with_pos, detrend_feats

DESC = 'data/scent_description_en.csv'
ALPHA = 100.0
NPERM = 2000
RUNS = ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9])       # scent indices in each half-session


def scent_texts(dsc):
    """Map each scent to its own phrases. Matching is exact on the numeric id, not substring:
    `contains('12')` would also catch 'T125'/'B12', which is how an earlier script matched."""
    out = {}
    for i, s in enumerate(SCENTS):
        num = ''.join(ch for ch in s if ch.isdigit())
        ids = dsc['scent_id'].astype(str)
        digits = ids.str.replace(r'\D', '', regex=True)
        rows = dsc[digits == num]
        out[i] = [str(t) for t in rows['description_en'].dropna().tolist()]
    return out


def retrieve_acc(data, E, run, rng=None, shuffle_text=False):
    """Leave-one-trial-out within one run; retrieve among that run's 5 scent centroids."""
    gal = list(run)
    Eg = E[gal].copy()
    if shuffle_text:
        Eg = Eg[rng.permutation(len(gal))]
    Egn = Eg / (np.linalg.norm(Eg, axis=1, keepdims=True) + 1e-12)
    hits, tot = 0, 0
    for s in sorted(data):
        X, y, pos = data[s]
        m = np.isin(y, gal)
        Xr, yr, pr = X[m], y[m], pos[m]
        if len(yr) < 10:
            continue
        Xr = detrend_feats(Xr, pr)                    # remove within-run position drift
        T = np.stack([Egn[gal.index(int(t))] for t in yr])
        for i in range(len(yr)):
            tr = np.arange(len(yr)) != i
            if len(set(yr[tr])) < len(gal):           # every gallery scent must be trainable
                continue
            sc = StandardScaler().fit(Xr[tr])
            P = Ridge(alpha=ALPHA).fit(sc.transform(Xr[tr]), T[tr]).predict(
                sc.transform(Xr[i:i + 1]))
            P = P / (np.linalg.norm(P) + 1e-12)
            pred = gal[int(np.argmax(P @ Egn.T))]
            hits += int(pred == int(yr[i])); tot += 1
    return hits / tot if tot else np.nan, tot


def main():
    dsc = pd.read_csv(DESC)
    txt = scent_texts(dsc)
    print(f"[perfume REAL free-text retrieval] {len(dsc)} phrases; per scent: "
          f"{ {SCENTS[i]: len(v) for i, v in txt.items()} }\n", flush=True)
    missing = [SCENTS[i] for i, v in txt.items() if not v]
    if missing:
        print(f"  !! no phrases for {missing} -- cannot build a gallery entry"); return

    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E = np.stack([enc.encode(txt[i], normalize_embeddings=True).astype(np.float64).mean(0)
                  for i in range(len(SCENTS))])
    data = load_with_pos()
    print(f"  {len(data)} subjects\n", flush=True)

    rng = np.random.default_rng(11)
    res = {}
    for ri, run in enumerate(RUNS):
        real, tot = retrieve_acc(data, E, run)
        shuf = [retrieve_acc(data, E, run, rng, shuffle_text=True)[0] for _ in range(20)]
        Er = rng.standard_normal(E.shape); Er /= np.linalg.norm(Er, axis=1, keepdims=True)
        randgal, _ = retrieve_acc(data, Er, run)
        p = (np.sum(np.array(shuf) >= real) + 1) / (len(shuf) + 1)
        print(f"  run {ri + 1} (scents {[SCENTS[i] for i in run]})")
        print(f"     Hit@1 real       = {real:.3f}   ({tot} held-out trials)")
        print(f"     shuffled-text    = {np.mean(shuf):.3f}   <- the MEASURED floor")
        print(f"     random-embedding = {randgal:.3f}")
        print(f"     nominal chance   = {1 / len(run):.3f}")
        print(f"     p (real vs shuffled) = {p:.3f}\n", flush=True)
        res[f'run{ri + 1}'] = dict(real=real, shuf=float(np.mean(shuf)), randgal=randgal,
                                   nominal=1 / len(run), p=float(p), n_trials=tot)

    m_real = np.mean([v['real'] for v in res.values()])
    m_shuf = np.mean([v['shuf'] for v in res.values()])
    print("================ VERDICT ================")
    print(f"  mean Hit@1 = {m_real:.3f}   measured floor = {m_shuf:.3f}   nominal = 0.200")
    print("  This is the first time the 733 real human phrases have been used AS TEXT.")
    print("  Read against the MEASURED floor, not the nominal 0.200.")
    json.dump(res, open(os.path.join(SCR, 'perfume_real_text_retrieval.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
