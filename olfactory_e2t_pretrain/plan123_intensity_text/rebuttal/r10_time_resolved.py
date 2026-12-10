"""
Camera-ready analysis T -- a modern time-resolved baseline on Int-A.
================================================================
Would a modern time-resolved model move the result above the line? The submitted Table 4 only bins
hand-made band power. Here deep models read the waveform itself.

Same setting as the Table-2 raw read-out: per participant, leave one odorant out (other two + clean air
train), linear + quadratic acquisition trend fitted on training rows only, Spearman within the held-out
odorant, mean over odorants, same trial filter. The decision is a paired test against whole-trial ridge
(zs_raw, must reproduce +0.0786) across participants, like Table 4's "vs whole" column.

Fixed in advance, not tuned on test data: EEGNet-8,2 (primary), ShallowConvNet (secondary), 256 Hz, AdamW lr 1e-3,
weight decay 1e-4, batch 16, 100 epochs, MSE on the z-scored rating, predictions averaged over 3 seeds.
Inputs: per-trial DC removed; per-channel log-variance trend removed in-fold (the waveform analogue of
detrending the features); per-channel z-score from training rows.

Sanity checks: (a) ratings shuffled across trials, few draws, for a mean near 0 only -- NOT a p-value;
(b) pre-stimulus input only; (c) positive control, predicting the trial's own low-gamma power.
"""
import os, sys, glob, json, time, argparse, warnings, numpy as np
warnings.filterwarnings('ignore')
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
SCR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # plan123_intensity_text/
OUT = os.path.join(SCR, 'rebuttal')
sys.path.insert(0, SCR); sys.path.insert(0, OUT)
import torch, torch.nn as nn
from scipy.signal import resample_poly
from scipy.stats import spearmanr, ttest_rel, ttest_1samp, wilcoxon
from joblib import Parallel, delayed
from t7hj2_intensity_text import D, feats_bp
from t7hj2_timefreq_features import load_tv, CODEMAP
from r9_roi_band import zs_raw

FS, EPOCHS, BS, LR, WD = 256, 100, 16, 1e-3, 1e-4
SEEDS = (0, 1, 2)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
FULL = list(range(24))


class EEGNet(nn.Module):
    def __init__(s, nch, T, F1=8, D_=2, F2=16, drop=.5):
        super().__init__()
        s.temporal = nn.Sequential(nn.Conv2d(1, F1, (1, FS // 2), padding='same', bias=False), nn.BatchNorm2d(F1))
        s.spatial = nn.Conv2d(F1, F1 * D_, (nch, 1), groups=F1, bias=False)
        s.rest = nn.Sequential(nn.BatchNorm2d(F1 * D_), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(drop),
                               nn.Conv2d(F1 * D_, F1 * D_, (1, 32), padding='same', groups=F1 * D_, bias=False),
                               nn.Conv2d(F1 * D_, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
                               nn.AvgPool2d((1, 8)), nn.Dropout(drop), nn.Flatten())
        with torch.no_grad():
            n = s.rest(s.spatial(s.temporal(torch.zeros(2, 1, nch, T)))).shape[1]
        s.out = nn.Linear(n, 1)

    def forward(s, x):
        return s.out(s.rest(s.spatial(s.temporal(x))))

    def constrain(s):
        with torch.no_grad():
            s.spatial.weight.data = torch.renorm(s.spatial.weight.data, 2, 0, 1.0)


class Shallow(nn.Module):
    def __init__(s, nch, T, n=40, drop=.5):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv2d(1, n, (1, 25), bias=False), nn.Conv2d(n, n, (nch, 1), bias=False), nn.BatchNorm2d(n))
        s.pool = nn.AvgPool2d((1, 75), stride=(1, 15)); s.drop = nn.Dropout(drop)
        with torch.no_grad():
            k = s.pool(s.conv(torch.zeros(2, 1, nch, T))).flatten(1).shape[1]
        s.out = nn.Linear(k, 1)

    def forward(s, x):
        return s.out(s.drop(torch.log(torch.clamp(s.pool(s.conv(x) ** 2), min=1e-7)).flatten(1)))

    def constrain(s):
        pass


def build(name, nch, T):
    return {'eegnet': EEGNet, 'shallow': Shallow}[name](nch, T)


def load_subject(p):
    sid = int(os.path.basename(os.path.dirname(p)))
    trials, ti, fs, tvec = load_tv(p)
    F = feats_bp(trials, fs)
    r, idx = ti[:, 2].astype(float), ti[:, 1].astype(float)
    od = np.array([CODEMAP.get(int(c), -1) for c in ti[:, 0]])
    ok = np.isfinite(r) & np.isfinite(idx) & (od >= 0) & np.isfinite(F).all(1)
    if ok.sum() < 40 or len(set(od[ok & (od < 3)])) < 3:
        return None
    w = np.where(ok)[0]; o = np.argsort(idx[w]); w = w[o]
    X = np.stack([np.asarray(trials[i], float) for i in w])
    assert fs == 512
    X = resample_poly(X, 1, 2, axis=-1)
    tv = np.asarray(tvec, float)[::2][:X.shape[-1]]
    return dict(sid=sid, X=X, F=F[w], r=r[w], idx=idx[w], od=od[w], tv=tv)


def fold(S, H, y_raw, window):
    od, idx = S['od'], S['idx']
    te = od == H; tr = np.isin(od, [o for o in (0, 1, 2) if o != H]) | (od == 3)
    if te.sum() < 8 or tr.sum() < 20:
        return None
    Z = np.vstack([np.ones_like(idx), idx, idx ** 2]).T
    y = y_raw - Z @ np.linalg.lstsq(Z[tr], y_raw[tr], rcond=None)[0]
    X = S['X']
    if window == 'pre':
        X = X[..., S['tv'] < 0]
    X = X - X.mean(-1, keepdims=True)
    L = np.log(X.var(-1) + 1e-30)                       # n x channels, in-fold amplitude drift
    tr_L = Z @ np.linalg.lstsq(Z[tr], L[tr], rcond=None)[0]
    X = X * np.exp(-(tr_L - tr_L[tr].mean(0)) / 2)[:, :, None]
    X = X / X[tr].std(axis=(0, 2), keepdims=True)
    return X.astype(np.float32), y, tr, te


def fit_predict(name, Xtr, ytr, Xte, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m, sd = ytr.mean(), ytr.std() + 1e-8
    Xt = torch.tensor(Xtr[:, None], device=DEV); yt = torch.tensor((ytr - m) / sd, dtype=torch.float32, device=DEV)
    Xv = torch.tensor(Xte[:, None], device=DEV)
    net = build(name, Xtr.shape[1], Xtr.shape[2]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    n = len(yt); last = torch.inf
    for _ in range(EPOCHS):
        net.train(); perm = torch.randperm(n, device=DEV)
        for i in range(0, n, BS):
            b = perm[i:i + BS]
            if len(b) < 2:
                continue
            loss = ((net(Xt[b]).squeeze(1) - yt[b]) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); net.constrain(); last = loss.item()
    net.eval()
    with torch.no_grad():
        return net(Xv).squeeze(1).cpu().numpy(), last


def score(S, name, y_raw, window='full', seeds=SEEDS, base_seed=0):
    acc = []
    for H in (0, 1, 2):
        f = fold(S, H, y_raw, window)
        if f is None:
            continue
        X, y, tr, te = f
        pred = np.mean([fit_predict(name, X[tr], y[tr], X[te], base_seed + 1000 * S['sid'] + 10 * H + s)[0] for s in seeds], 0)
        acc.append(spearmanr(pred, y[te]).correlation)
    return float(np.nanmean(acc)) if len(acc) >= 2 else np.nan


def run_subject(p, jobs):
    torch.set_num_threads(1)
    S = load_subject(p)
    if S is None:
        return None
    sid, out, rng = S['sid'], {}, np.random.default_rng(7000 + S['sid'])
    if 'ridge' in jobs:
        out['ridge'] = zs_raw(S['F'], S['r'], S['od'], S['idx'], FULL)
    for name in ('eegnet', 'shallow'):
        if f'{name}_real' in jobs:
            out[f'{name}_real'] = score(S, name, S['r'])
        if f'{name}_pre' in jobs:
            out[f'{name}_pre'] = score(S, name, S['r'], window='pre', seeds=SEEDS[:1])
        if f'{name}_shuf' in jobs:
            out[f'{name}_shuf'] = [score(S, name, rng.permutation(S['r']), seeds=SEEDS[:1], base_seed=50000 * (k + 1)) for k in range(jobs[f'{name}_shuf'])]
        if f'{name}_pos' in jobs:
            out[f'{name}_pos'] = score(S, name, S['F'][:, 16:20].mean(1), seeds=SEEDS[:1])
    return sid, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--subjects', type=int, default=0); ap.add_argument('--njobs', type=int, default=6)
    ap.add_argument('--nshuf', type=int, default=5); ap.add_argument('--tag', default='')
    a = ap.parse_args()
    subs = sorted(glob.glob(os.path.join(D, 'data', '*', 'source_data.mat')), key=lambda x: int(os.path.basename(os.path.dirname(x))))
    use = subs[:a.subjects] if a.subjects else subs
    jobs = dict(ridge=1, eegnet_real=1, shallow_real=1, eegnet_pre=1, shallow_pre=1, eegnet_shuf=a.nshuf, shallow_shuf=a.nshuf)
    print(f"[Rebuttal T: time-resolved baseline] device={DEV} | {len(use)} participants | {EPOCHS} epochs, {len(SEEDS)} seeds | {a.nshuf} shuffle draws", flush=True)
    t0 = time.time()
    # positive control on the first 6 participants only
    pos = dict(eegnet_pos=1, shallow_pos=1)
    Rp = Parallel(n_jobs=a.njobs)(delayed(run_subject)(p, pos) for p in subs[:6])
    Rp = [x for x in Rp if x]
    for n in ('eegnet', 'shallow'):
        print(f"  positive control (predict own low-gamma power, 6 participants): {n} rho = {np.nanmean([d[n + '_pos'] for _, d in Rp]):+.3f}", flush=True)
    print(f"  [{time.time() - t0:.0f}s]", flush=True)
    R = Parallel(n_jobs=a.njobs)(delayed(run_subject)(p, jobs) for p in use)
    RES = {s: d for s, d in [x for x in R if x]}; SID = sorted(RES)
    g = lambda k: np.array([RES[s][k] for s in SID], float)
    base = g('ridge')
    print(f"\n  n = {len(SID)} | whole-trial ridge {np.nanmean(base):+.4f} (Table 2 raw in-fold: +0.0786)")
    print(f"{'model':10s}{'rho':>9s}{'n>0':>8s}{'shuffled':>10s}{'pre-stim':>10s}{'vs 0 (t)':>10s}{'vs ridge (t)':>14s}{'(Wilcoxon)':>12s}{'diff 95% CI':>20s}")
    summ = dict(ridge=float(np.nanmean(base)))
    for n in ('eegnet', 'shallow'):
        v = g(n + '_real'); k = np.isfinite(v) & np.isfinite(base); d = v[k] - base[k]
        sh = np.array([RES[s][n + '_shuf'] for s in SID], float); pre = g(n + '_pre')
        rng = np.random.default_rng(1); bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
        p0, pr, pw = ttest_1samp(v[k], 0).pvalue, ttest_rel(v[k], base[k]).pvalue, wilcoxon(d).pvalue
        summ[n] = dict(rho=float(v[k].mean()), n_pos=int((v[k] > 0).sum()), n=int(k.sum()), shuffled=float(np.nanmean(sh)), pre=float(np.nanmean(pre)), p_vs_0=float(p0), p_vs_ridge=float(pr), p_vs_ridge_wilcoxon=float(pw), diff=float(d.mean()), diff_ci=[float(lo), float(hi)])
        print(f"{n:10s}{v[k].mean():>+9.4f}{int((v[k] > 0).sum()):>5d}/{k.sum():<2d}{np.nanmean(sh):>+10.4f}{np.nanmean(pre):>+10.4f}{p0:>10.4f}{pr:>14.4f}{pw:>12.4f}   [{lo:+.3f}, {hi:+.3f}]")
    print(f"\n  total {time.time() - t0:.0f}s. 'vs 0' is a one-sample t, not the 200-draw matched null; the shuffled column is a sanity mean from {a.nshuf} draws, not a test.")
    if not a.subjects:
        json.dump(dict(summary=summ, config=dict(FS=FS, EPOCHS=EPOCHS, BS=BS, LR=LR, WD=WD, SEEDS=SEEDS, nshuf=a.nshuf), per_subject={str(s): RES[s] for s in SID}), open(os.path.join(OUT, 'r10_time_resolved.json'), 'w'), indent=1)
        print('[saved] rebuttal/r10_time_resolved.json')


if __name__ == '__main__':
    main()
