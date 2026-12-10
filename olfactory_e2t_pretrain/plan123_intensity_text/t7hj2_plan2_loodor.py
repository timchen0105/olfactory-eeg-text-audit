"""
PLAN 2: does the t7hj2 EEG->intensity-TEXT alignment GENERALIZE TO AN UNSEEN ODORANT?
=====================================================================================
Plan 3 showed a within-subject weak positive with all 3 odorants mixed. Plan 2 is the stronger,
zero-shot-to-a-new-odor version the user originally wanted: LEAVE-ONE-ODORANT-OUT. Train the
EEG->intensity-text ladder map on 2 odorants (+clean air anchors the low end), then RETRIEVE the
correct intensity phrase for the HELD-OUT 3rd odorant's trials (never seen in training). Pool the
zero-shot predictions across the 3 held-out folds -> one Spearman(predicted, true rating) per
subject. If it survives, the intensity-text alignment is ODOR-GENERAL (transfers to a new odor
identity), not per-odor lookup.

t7hj2 odorants (trialinfo col0): A={1,8}, B={2,16}, C={4,32}; air=64. Per-trial intensity=col2.
Controls (each pooled the same way): shuffle-target null, shuffle-text ladder, numeric baseline,
random-ordinal ladder. Feature = 24-d band-power (audited winner). Run with air-in-train and
odorants-only. CPU-parallel; OMP_NUM_THREADS=1.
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
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
import sys
sys.path.insert(0, SCRIPT_DIR)
from t7hj2_intensity_text import load, feats_bp, quantize, retrieve_levels, LADDER, NRUNG
from scipy.stats import spearmanr, ttest_rel, ttest_1samp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed

D = os.path.join(PROJECT_ROOT, 'raw_data/external_olfactory/lundstrom_t7hj2')
SCR = SCRIPT_DIR
ALPHA = 100.0
CODEMAP = {1:0, 8:0, 2:1, 16:1, 4:2, 32:2, 64:3}   # 3 odorants (0,1,2) + air (3)


def _resid(v, t):
    Z = np.vstack([np.ones_like(t), t, t**2]).T
    return v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]


def fit_predict(Ftr, Ttr, Fte):
    sc = StandardScaler().fit(Ftr)
    m = Ridge(alpha=ALPHA).fit(sc.transform(Ftr), Ttr)
    return m.predict(sc.transform(Fte))


def loo_odorant(F, r, od, E_text, E_rand, axis_text, include_air, r_for_target=None):
    """Pool zero-shot predictions over the 3 held-out odorants. r_for_target lets the null use a
    permuted rating for TRAINING/eval while everything else identical."""
    rt = r if r_for_target is None else r_for_target
    preds = {k: [] for k in ['text', 'axis', 'rand', 'shuf', 'num']}
    tru = []
    rng = np.random.default_rng(0)
    perm_text = rng.permutation(NRUNG); Es = E_text[perm_text]; inv_s = np.argsort(perm_text)
    for H in [0, 1, 2]:
        te = od == H
        tr = np.isin(od, [o for o in [0, 1, 2] if o != H])
        if include_air:
            tr = tr | (od == 3)
        if te.sum() < 8 or tr.sum() < 20:
            continue
        btr = quantize(rt[tr])
        Pt = fit_predict(F[tr], E_text[btr], F[te]); preds['text'].append(retrieve_levels(Pt, E_text)); preds['axis'].append(Pt @ axis_text)
        Pr = fit_predict(F[tr], E_rand[btr], F[te]); preds['rand'].append(retrieve_levels(Pr, E_rand))
        Ps = fit_predict(F[tr], Es[btr], F[te]);     preds['shuf'].append(inv_s[retrieve_levels(Ps, Es)])
        preds['num'].append(fit_predict(F[tr], rt[tr].astype(float), F[te]))
        tru.append(rt[te])
    if len(tru) < 2:
        return None
    name = {'text': 'text_rho', 'axis': 'text_axis_rho', 'rand': 'rand_rho', 'shuf': 'shuftext_rho', 'num': 'numeric_rho'}
    out = {}
    for k, nm in name.items():
        # POOLED across held-out odorants
        out[nm] = spearmanr(np.concatenate(preds[k]), np.concatenate(tru)).correlation
        # AVERAGED within each held-out odorant (removes cross-odorant offset / Simpson's paradox)
        pf = [spearmanr(p, t).correlation for p, t in zip(preds[k], tru) if len(t) >= 5]
        out['w_' + nm] = float(np.nanmean(pf)) if pf else np.nan
    return out


def run_subject(sid, F, r, od, idx, E_text, E_rand, axis_text, include_air, detrend=False):
    if detrend:
        F = np.column_stack([_resid(F[:, j], idx) for j in range(F.shape[1])]); r = _resid(r, idx)
    real = loo_odorant(F, r, od, E_text, E_rand, axis_text, include_air)
    if real is None:
        return sid, None
    rng = np.random.default_rng(100 + sid)
    null = loo_odorant(F, r, od, E_text, E_rand, axis_text, include_air, r_for_target=rng.permutation(r))
    real['null_rho'] = null['text_rho'] if null else np.nan
    real['w_null_rho'] = null['w_text_rho'] if null else np.nan
    return sid, real


def main():
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')),
                  key=lambda x: int(os.path.basename(os.path.dirname(x))))
    print(f"[t7hj2 plan2] leave-one-ODORANT-out zero-shot intensity-text | {len(subs)} subjects", flush=True)
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
    E_text = enc.encode(LADDER, normalize_embeddings=True).astype(np.float64)
    axis_text = E_text[-1] - E_text[0]; axis_text /= np.linalg.norm(axis_text)
    E_rand = np.random.default_rng(1).standard_normal((NRUNG, 384)); E_rand /= np.linalg.norm(E_rand, axis=1, keepdims=True)

    def prep(p):
        sid = int(os.path.basename(os.path.dirname(p)))
        tr, ti, fs = load(p); F = feats_bp(tr, fs)
        r = ti[:, 2].astype(float); code = ti[:, 0].astype(int); idx = ti[:, 1].astype(float)
        od = np.array([CODEMAP.get(c, -1) for c in code])
        ok = np.isfinite(r) & np.isfinite(idx) & np.isfinite(F).all(1) & (od >= 0)
        return sid, F[ok], r[ok], od[ok], idx[ok]
    R = Parallel(n_jobs=min(16, len(subs)))(delayed(prep)(p) for p in subs)
    DATA = {sid: (F, r, od, idx) for sid, F, r, od, idx in R if len(r) >= 40 and len(set(od[od < 3])) == 3}
    print(f"  usable subjects (all 3 odorants present): {len(DATA)}", flush=True)

    allres = {}
    for include_air, detrend in [(True, False), (False, False), (True, True)]:
        tag = ('air-in-train' if include_air else 'odorants-only') + ('+detrend' if detrend else '')
        res = Parallel(n_jobs=min(16, len(DATA)))(
            delayed(run_subject)(sid, F, r, od, idx, E_text, E_rand, axis_text, include_air, detrend)
            for sid, (F, r, od, idx) in DATA.items())
        res = {sid: o for sid, o in res if o is not None}
        def col(k): return np.array([o[k] for o in res.values()], float)
        base = ['text_rho', 'text_axis_rho', 'rand_rho', 'shuftext_rho', 'numeric_rho']
        n = len(res)
        for scope, nk, pref in [('POOLED across held-out odorants', 'null_rho', ''),
                                ('WITHIN each held-out odorant (Simpson-proof)', 'w_null_rho', 'w_')]:
            null = col(nk)
            print(f"\n===== {tag} | {scope}  (n={n}) =====", flush=True)
            print(f"{'target':16s}{'meanRho':>9s}{'>0':>6s}{'vsNull p':>10s}{'vs0 p':>9s}", flush=True)
            for k in base + [nk]:
                key = (pref + k) if k in base else k
                v = col(key); vv = v[np.isfinite(v)]
                pv = ttest_rel(v, null, nan_policy='omit').pvalue if k in base else np.nan
                p0 = ttest_1samp(vv, 0).pvalue
                print(f"{key:16s}{vv.mean():>+9.3f}{int((vv>0).sum()):>6d}{pv:>10.4f}{p0:>9.4f}", flush=True)
        allres[tag] = {k: col(k).tolist() for k in base + ['null_rho'] + ['w_' + b for b in base] + ['w_null_rho']}
    json.dump(allres, open(os.path.join(SCR, 't7hj2_plan2_loodor.json'), 'w'), indent=2)
    print("\n[read] POSITIVE (odor-GENERAL) = text/numeric zero-shot ρ > shuffle-target null (vsNull p<.05) "
          "for a HELD-OUT odorant. If ~0/ns, the Plan-3 alignment is per-odor (does not transfer to new odors).")


if __name__ == '__main__':
    main()
