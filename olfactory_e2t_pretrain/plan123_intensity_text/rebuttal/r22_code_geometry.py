"""
Camera-ready analysis r22 — geometry of the Table 5 targets
===========================================================
The published Table 5 caption states three geometric facts about the targets it compares:
  * the seven-phrase ladder has adjacent cosine 0.789 (mean cosine between neighbouring rungs);
  * the 20 random seven-point codes have adjacent cosine 0.006 (the MEAN over all 20 codes);
  * on its own end-to-end axis, a random code's ends sit at about +-0.71 and every middle rung
    within +-0.15, so a random code carries a contrast between its extremes and no graded order.
This script recomputes all three with exactly the construction of `r2_random_axis_infold.py`:
the SBERT ladder (all-MiniLM-L6-v2, normalised embeddings); random codes drawn from seeds
1000..1019 as standard normal vectors in 384 dimensions with rows normalised; and each code's
own axis u = (e6 - e0) / ||e6 - e0||. No EEG is used.

Note: `run_logs/randaxis_persub.log` (from `t7hj2_random_axis_control.py`) prints a random
adjacent cosine of +0.035. That value is for the FIRST random code only (seed 1000, `rand00`),
not the mean over the 20 codes that the published caption reports.
"""
import os, sys, json, numpy as np

SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR)
from t7hj2_intensity_text import LADDER, NRUNG

NRAND = 20


def adjacent_cos(E):
    return float(np.mean([E[k] @ E[k + 1] for k in range(len(E) - 1)]))


def main():
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_text = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    ax_t = E_text[-1] - E_text[0]; ax_t /= np.linalg.norm(ax_t)
    adj_text, proj_text = adjacent_cos(E_text), E_text @ ax_t
    print(f"[r22: Table 5 target geometry] {NRUNG}-phrase ladder vs {NRAND} random {NRUNG}-point "
          f"codes (seeds 1000..{1000 + NRAND - 1}), construction of r2_random_axis_infold.py\n")
    print(f"  phrase ladder: adjacent cosine {adj_text:+.3f}; rungs on its own end-to-end axis: "
          + " ".join(f"{v:+.2f}" for v in proj_text))

    rows = []
    for i in range(NRAND):
        Er = np.random.default_rng(1000 + i).standard_normal((NRUNG, 384))
        Er /= np.linalg.norm(Er, axis=1, keepdims=True)
        axr = Er[-1] - Er[0]; axr /= np.linalg.norm(axr)
        pr = Er @ axr
        rows.append(dict(code=f'rand{i:02d}', seed=1000 + i, adjacent_cos=adjacent_cos(Er),
                         end_e0=float(pr[0]), end_e6=float(pr[-1]),
                         middle=[float(v) for v in pr[1:-1]],
                         max_abs_middle=float(np.max(np.abs(pr[1:-1])))))
    print(f"\n  {'code':8s}{'seed':>6s}{'adjacent cos':>14s}{'end e0':>9s}{'end e6':>9s}"
          f"{'max |middle|':>14s}")
    for r in rows:
        print(f"  {r['code']:8s}{r['seed']:>6d}{r['adjacent_cos']:>+14.3f}{r['end_e0']:>+9.3f}"
              f"{r['end_e6']:>+9.3f}{r['max_abs_middle']:>14.3f}")

    adj = np.array([r['adjacent_cos'] for r in rows])
    e0 = np.array([r['end_e0'] for r in rows]); e6 = np.array([r['end_e6'] for r in rows])
    mid = max(r['max_abs_middle'] for r in rows)
    print(f"\n  random codes, adjacent cosine: mean over the {NRAND} codes {adj.mean():+.3f} "
          f"(range {adj.min():+.3f} to {adj.max():+.3f}); the first code (rand00) alone {adj[0]:+.3f}")
    print(f"  random codes, ends on their own axis: mean e0 {e0.mean():+.3f}, mean e6 {e6.mean():+.3f} "
          f"(e0 from {e0.min():+.3f} to {e0.max():+.3f}, e6 from {e6.min():+.3f} to {e6.max():+.3f})")
    print(f"  random codes, middle rungs on their own axis: every |projection| <= {mid:.3f}")

    json.dump(dict(text=dict(adjacent_cos=adj_text, axis_projection=[float(v) for v in proj_text]),
                   random=dict(n_codes=NRAND, adjacent_cos_mean=float(adj.mean()),
                               adjacent_cos_first_code=float(adj[0]),
                               adjacent_cos_range=[float(adj.min()), float(adj.max())],
                               end_e0_mean=float(e0.mean()), end_e6_mean=float(e6.mean()),
                               end_e0_range=[float(e0.min()), float(e0.max())],
                               end_e6_range=[float(e6.min()), float(e6.max())],
                               max_abs_middle=float(mid), codes=rows)),
              open(os.path.join(OUT, 'r22_code_geometry.json'), 'w'), indent=1)
    print("\n[saved] rebuttal/r22_code_geometry.json")


if __name__ == '__main__':
    main()
