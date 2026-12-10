"""
Camera-ready analysis T2 -- hyperparameter settings for the time-resolved baseline (r10).
====================================================================================
r10 ran EEGNet and ShallowConvNet at one fixed setting. Here each model runs a small grid, fixed BEFORE
looking at any result of this script, and is compared with whole-trial ridge (alpha = 100, +0.0786) exactly as in r10:
same folds, same inputs, same 3-seed ensemble, paired across participants.

Grid: lr {1e-3, 3e-4} x dropout {.5, .25} x weight decay {1e-4, 1e-2} x epochs {20, 50, 100} = 24 settings per model.
(lr 1e-3, dropout .5, wd 1e-4, 100 epochs is r10's setting and must roughly reproduce +0.0353 / +0.0544.)

Decision rule, also fixed in advance:
  * each setting: mean rho, paired t and Wilcoxon against ridge, uncorrected;
  * the "best" setting is picked on the same test folds, which FAVOURS the deep models while ridge keeps one fixed alpha;
  * an honest tuned estimate: each participant gets the setting that did best on the other 44 participants;
  * every setting that significantly beats ridge is printed, none is dropped.
"""
import os, sys, glob, json, time, argparse, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT)
from r10_time_resolved import *   # also pulls D, load_subject, fold, EEGNet, Shallow, DEV, BS, SEEDS

CACHE = '/dev/shm/r10b'
PARTS = os.path.join(CACHE, 'parts')
LRS, DROPS, WDS, CKPTS = (1e-3, 3e-4), (.5, .25), (1e-4, 1e-2), (20, 50, 100)
MODELS = dict(eegnet=EEGNet, shallow=Shallow)
GRID = [(l, d, w) for w in WDS for d in DROPS for l in LRS]      # r10's setting comes first


def cache_subject(p):
    S = load_subject(p)
    if S is None:
        return None
    np.save(os.path.join(CACHE, f"{S['sid']}_X.npy"), S.pop('X'))
    np.savez(os.path.join(CACHE, f"{S['sid']}_meta.npz"), **S)
    return S['sid']


def load_cached(sid):
    S = dict(np.load(os.path.join(CACHE, f'{sid}_meta.npz')))
    S['X'] = np.asarray(np.load(os.path.join(CACHE, f'{sid}_X.npy'), mmap_mode='r'))
    S['sid'] = sid
    return S


def fit_ckpts(name, Xtr, ytr, Xte, seed, lr, drop, wd):
    torch.manual_seed(seed); np.random.seed(seed)
    m, sd = ytr.mean(), ytr.std() + 1e-8
    Xt = torch.tensor(Xtr[:, None], device=DEV); yt = torch.tensor((ytr - m) / sd, dtype=torch.float32, device=DEV)
    Xv = torch.tensor(Xte[:, None], device=DEV)
    net = MODELS[name](Xtr.shape[1], Xtr.shape[2], drop=drop).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    n, out = len(yt), {}
    for ep in range(1, max(CKPTS) + 1):
        net.train(); perm = torch.randperm(n, device=DEV)
        for i in range(0, n, BS):
            b = perm[i:i + BS]
            if len(b) < 2:
                continue
            loss = ((net(Xt[b]).squeeze(1) - yt[b]) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); net.constrain()
        if ep in CKPTS:
            net.eval()
            with torch.no_grad():
                out[ep] = net(Xv).squeeze(1).cpu().numpy()
    return out


def run_job(sid, name, lr, drop, wd):
    fn = os.path.join(PARTS, f'{name}_{lr}_{drop}_{wd}_{sid}.json')
    if os.path.exists(fn):
        return
    torch.set_num_threads(1)
    S = load_cached(sid)
    acc = {e: [] for e in CKPTS}
    for H in (0, 1, 2):
        f = fold(S, H, S['r'], 'full')
        if f is None:
            continue
        X, y, tr, te = f
        P = [fit_ckpts(name, X[tr], y[tr], X[te], 1000 * sid + 10 * H + s, lr, drop, wd) for s in SEEDS]
        for e in CKPTS:
            acc[e].append(spearmanr(np.mean([p[e] for p in P], 0), y[te]).correlation)
    res = {str(e): float(np.nanmean(acc[e])) if len(acc[e]) >= 2 else float('nan') for e in CKPTS}
    tmp = fn + '.tmp'
    json.dump(res, open(tmp, 'w')); os.replace(tmp, fn)


def report():
    r10 = json.load(open(os.path.join(OUT, 'r10_time_resolved.json')))
    SID = sorted(int(s) for s in r10['per_subject'])
    base = np.array([r10['per_subject'][str(s)]['ridge'] for s in SID], float)
    print(f"n = {len(SID)} | whole-trial ridge (alpha = 100) {np.nanmean(base):+.4f}")
    summ = dict(ridge=float(np.nanmean(base)), models={})
    for name in MODELS:
        V, keys = [], []
        for lr, drop, wd in GRID:
            parts = [os.path.join(PARTS, f'{name}_{lr}_{drop}_{wd}_{s}.json') for s in SID]
            if not all(os.path.exists(f) for f in parts):
                continue                                     # only complete settings are ever reported
            J = [json.load(open(f)) for f in parts]
            for e in CKPTS:
                V.append([j[str(e)] for j in J]); keys.append((lr, drop, wd, e))
        if not V:
            continue
        V = np.array(V, float); mean = np.nanmean(V, 1)
        rows = []
        print(f"\n{name}: {len(keys)} complete settings | lr  drop  wd  epochs | rho  n>0  p vs ridge (t) (Wilcoxon) | sorted by rho")
        for i in np.argsort(-mean):
            k = np.isfinite(V[i]) & np.isfinite(base); d = V[i][k] - base[k]
            pt, pw = ttest_rel(V[i][k], base[k]).pvalue, wilcoxon(d).pvalue
            rows.append(dict(setting=keys[i], rho=float(V[i][k].mean()), n_pos=int((V[i][k] > 0).sum()), n=int(k.sum()), p_t=float(pt), p_w=float(pw), diff=float(d.mean())))
            print(f"  {keys[i][0]:<7g}{keys[i][1]:<5g}{keys[i][2]:<7g}{keys[i][3]:<4d}{V[i][k].mean():>+8.4f}{int((V[i][k] > 0).sum()):>4d}/{k.sum()}{pt:>8.4f}{pw:>8.4f}{'  ** beats ridge' if d.mean() > 0 and pt < .05 else ''}")
        # honest tuned estimate: the setting that did best on the other participants
        loo = np.array([V[np.argmax(np.nanmean(np.delete(V, s, 1), 1)), s] for s in range(V.shape[1])], float)
        k = np.isfinite(loo) & np.isfinite(base)
        lt, lw = ttest_rel(loo[k], base[k]).pvalue, wilcoxon(loo[k] - base[k]).pvalue
        best = rows[0]; above = sum(r['rho'] > np.nanmean(base) for r in rows); wins = sum(r['diff'] > 0 and r['p_t'] < .05 for r in rows); losses = sum(r['diff'] < 0 and r['p_t'] < .05 for r in rows)
        print(f"  best: {best['setting']} rho {best['rho']:+.4f}, p vs ridge {best['p_t']:.4f} (Wilcoxon {best['p_w']:.4f})")
        print(f"  settings with mean above ridge: {above}/{len(rows)}; significantly above: {wins}; significantly below: {losses} (uncorrected)")
        print(f"  setting chosen on the other participants: rho {loo[k].mean():+.4f}, p vs ridge {lt:.4f} (Wilcoxon {lw:.4f})")
        rep = [r for r in rows if tuple(r['setting']) == (1e-3, .5, 1e-4, 100)]
        if rep:
            print(f"  r10's own setting here: {rep[0]['rho']:+.4f} (r10: {r10['summary'][name]['rho']:+.4f})")
        summ['models'][name] = dict(rows=rows, loo=dict(rho=float(loo[k].mean()), p_t=float(lt), p_w=float(lw)), above=int(above), wins=int(wins), losses=int(losses))
    json.dump(summ, open(os.path.join(OUT, 'r10b_grid.json'), 'w'), indent=1)
    print('\n[saved] rebuttal/r10b_grid.json')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--njobs', type=int, default=18); ap.add_argument('--report', action='store_true')
    a = ap.parse_args()
    if a.report:
        return report()
    os.makedirs(PARTS, exist_ok=True)
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')), key=lambda x: int(os.path.basename(os.path.dirname(x))))
    t0 = time.time()
    SID = [s for s in Parallel(n_jobs=a.njobs)(delayed(cache_subject)(p) for p in subs) if s is not None]
    print(f"[Rebuttal T2: grid] device={DEV} | {len(SID)} participants | {len(GRID)} training settings x {len(MODELS)} models, epochs {CKPTS} | cached in {time.time() - t0:.0f}s", flush=True)
    for lr, drop, wd in GRID:                                # setting by setting, so a cut-off run still leaves complete settings
        for name in MODELS:
            t1 = time.time()
            Parallel(n_jobs=a.njobs)(delayed(run_job)(s, name, lr, drop, wd) for s in SID)
            print(f"  {name} lr={lr} drop={drop} wd={wd}: {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
    report()


if __name__ == '__main__':
    main()
