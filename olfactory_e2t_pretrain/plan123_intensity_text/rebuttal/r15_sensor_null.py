"""
Camera-ready analysis r15 — the sensor-space check against a matched null of its own read-out
===========================================================================================
The paper checks on raw scalp EEG that the effect is not an artifact of the source-space pipeline
(Datasets: Int-A, the 16 participants whose raw recordings are released; zero-shot to an unseen
odorant with the clean-air trials in training; earlier detrending convention): rho = +0.108. That
value is `w_numeric_rho` in `t7hj2_sensor_plan23.py`: ridge trained on the rating, read out as the
predicted rating, scored within each held-out odorant.

The submitted version's p = .019 compared it with `w_null_rho`, which
`t7hj2_plan2_loodor.run_subject` fills with ONE permutation draw of a different read-out (the
phrase-ladder retrieval, `w_text_rho`). This script tests it against a matched null of the same
read-out, as everywhere else in the paper: each participant's ratings are permuted 200 times, the
leave-one-odorant-out pipeline is refitted for every draw, and the real values are compared with
each participant's null mean by a paired t-test. Published: p = .006, 13 of 16 participants above
their own null.

The pipeline is the one `t7hj2_sensor_plan23.main()` runs for "air-in-train+detrend": the same
loader (`load_sensor`), the same embeddings, the same whole-series detrending (`_resid`), and
`loo_odorant` unchanged. The first draw comes from the generator of `run_subject`
(`default_rng(100 + sid)`), so the submitted version's one-draw null is reproduced inside this run
and its p = .019 is printed for comparison. Nothing in t7hj2_sensor_plan23 or t7hj2_plan2_loodor
is modified; both are imported.
"""
import os, sys, json, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from scipy.stats import ttest_rel, ttest_1samp, wilcoxon
from sentence_transformers import SentenceTransformer
import t7hj2_sensor_plan23 as S          # changes the working directory to $OLFEEG_ROOT on import
from t7hj2_plan2_loodor import loo_odorant, _resid

NNULL = int(os.environ.get('NNULL', '200'))


def main():
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_text = enc.encode(S.LADDER, normalize_embeddings=True).astype(np.float64)
    axis = E_text[-1] - E_text[0]; axis /= np.linalg.norm(axis)
    E_rand = np.random.default_rng(1).standard_normal((S.NRUNG, 384))
    E_rand /= np.linalg.norm(E_rand, axis=1, keepdims=True)
    DATA = S.load_sensor()
    print(f"\n[Rebuttal r15: sensor-space matched null] Int-A raw scalp EEG | {len(DATA)} participants | "
          f"zero-shot, clean air in training, earlier (whole-series) detrending | {NNULL} matched nulls\n",
          flush=True)

    real, nullm, orig = {}, {}, {}
    for sid in sorted(DATA):
        F, r, od, idx = DATA[sid]
        Fd = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])]); rd = _resid(r, idx)
        res = loo_odorant(Fd, rd, od, E_text, E_rand, axis, True)
        if res is None:
            continue
        real[sid] = float(res['w_numeric_rho'])
        rng = np.random.default_rng(100 + sid)          # the generator of t7hj2_plan2_loodor.run_subject
        vals = []
        for i in range(NNULL):
            o = loo_odorant(Fd, rd, od, E_text, E_rand, axis, True, r_for_target=rng.permutation(rd))
            if o is None:
                continue
            if i == 0:
                orig[sid] = float(o['w_text_rho'])      # the null the submitted version used
            vals.append(o['w_numeric_rho'])
        nullm[sid] = float(np.nanmean(vals))
        print(f"  participant {sid:>2d}: rho {real[sid]:+.4f}   own null mean {nullm[sid]:+.4f}", flush=True)

    sids = sorted(real)
    v = np.array([real[s] for s in sids]); n = np.array([nullm[s] for s in sids])
    o1 = np.array([orig[s] for s in sids])
    p = float(ttest_rel(v, n).pvalue); pw = float(wilcoxon(v - n).pvalue)
    p0 = float(ttest_1samp(v, 0).pvalue); p_orig = float(ttest_rel(v, o1).pvalue)
    n_above = int((v > n).sum())
    print(f"\n  rho = {v.mean():+.4f}   matched null = {n.mean():+.4f}   paired t p = {p:.4f}   "
          f"Wilcoxon p = {pw:.4f}   ({len(sids)} participants, {n_above} above their own null)")
    print(f"  for comparison: against 0, p = {p0:.4f}; against the submitted version's null "
          f"(one draw of the phrase-ladder read-out), p = {p_orig:.4f}")
    json.dump(dict(nnull=NNULL, participants=sids, rho=float(v.mean()), null=float(n.mean()), p=p,
                   p_wilcoxon=pw, p_vs_zero=p0, p_submitted_null=p_orig, n=len(sids), n_above=n_above,
                   per_participant=dict(rho=v.tolist(), null_mean=n.tolist(), submitted_null=o1.tolist())),
              open(os.path.join(OUT, 'r15_sensor_null.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r15_sensor_null.json")


if __name__ == '__main__':
    main()
