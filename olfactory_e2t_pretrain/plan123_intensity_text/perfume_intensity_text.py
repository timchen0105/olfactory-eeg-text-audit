"""
PERFUME test: does the in-house perfume EEG align to the per-scent INTENSITY axis? (Plan-1 style)
================================================================================================
The perfume EEG is INTERLEAVED (true order recovered in dataset_factory.py `_TRIAL_SCENT_ORDER`;
the old `trial//3` block assumption was a bug), 10 scents × 3 reps = 30 trials/subject, 10 subjects.
Intensity per scent = 23-rater panel scale "淡 v.s. 濃" from ratings.xlsx (range -2.7..+1.7, NO
dominant outlier — unlike Kato's Cyc). Honest caveats vs t7hj2: panel (not subject-matched), per-
SCENT (not per-trial, only 3 reps), all scents pleasant.

Method = Plan-1 machinery: per-subject leave-one-SCENT-out zero-shot ridge EEG(band-power)->per-scent
intensity, reduced to a 10x10 response matrix W so predicted = W @ s for any target s; free
shuffle-text nulls. Group p = fraction of shared permutations whose across-subject mean rho >= real.
Controls: shuffle-text null (permute intensity<->scent), random-scalar acid, drop most-intense scent,
pleasantness target (does anything else align?), null-of-nulls. CPU-parallel; OMP_NUM_THREADS=1.
"""
import os, re, warnings, numpy as np, h5py, pandas as pd

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 2 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir)))
# -----------------------------------------------------------------------------
warnings.filterwarnings('ignore'); os.chdir(PROJECT_ROOT)
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'
from scipy.signal import welch
from scipy.stats import spearmanr, rankdata
from joblib import Parallel, delayed

H5 = 'data/scent_labram.h5'; RAT = 'data/ratings.xlsx'
FS = 200; BANDS = [(1,4),(4,8),(8,13),(13,30),(30,50),(50,90)]; ALPHA = 100.0; NPERM = 5000
SCENTS = ['No.31','No.38','No.22','No.25','No.46','No.12','No.50','No.14','No.13','No.4']
# INTERLEAVED true order (from LaBraM/experiments/dataset_factory.py, recovered from eeg_yu.zip)
ORDER = ['No.22','No.25','No.38','No.31','No.46','No.38','No.46','No.25','No.31','No.22',
         'No.31','No.46','No.22','No.38','No.25',
         'No.14','No.13','No.50','No.4','No.12','No.50','No.12','No.13','No.4','No.14',
         'No.4','No.12','No.14','No.50','No.13']


def zscore(v): v=np.asarray(v,float); return (v-v.mean())/(v.std()+1e-12)


def load_ratings():
    xl = pd.ExcelFile(RAT); num = lambda s: (int(re.search(r'(\d+)',str(s)).group(1)) if re.search(r'(\d+)',str(s)) else None)
    inten={}; pleas={}
    for sh in xl.sheet_names:
        df = xl.parse(sh, header=1)
        # 🔴 BUG FIXED 2026-07-27. This was `cint = df.columns[3]`, but ratings.xlsx column order is
        #   [0]'Unnamed: 0' [1]'香水編號' [2]'不喜歡 v.s. 喜歡'(liking)
        #   [3]'昏昏欲睡 v.s. 精神奕奕'(AROUSAL) [4]'淡 v.s. 濃'(INTENSITY) ...
        # so columns[3] is AROUSAL, not intensity. Every perfume result this project ever labelled
        # "intensity" — including the "detrend rescues intensity +0.04→+0.28" claim and the
        # within-run +0.235 — was actually AROUSAL. With the correct column, perfume's true
        # intensity is +0.010 (p=.45) within-run, i.e. NULL. Select by NAME, never by position.
        idc = df.columns[1]
        pick = lambda name: next(c for c in df.columns if str(c).replace(' ', '') == name)
        clike, cint = pick('不喜歡v.s.喜歡'), pick('淡v.s.濃')
        for _,r in df.iterrows():
            pid=num(r[idc])
            if pid is None: continue
            try: inten.setdefault(pid,[]).append(float(r[cint])); pleas.setdefault(pid,[]).append(float(r[clike]))
            except: pass
    gi=np.array([np.nanmean(inten[num(s)]) for s in SCENTS])
    gp=np.array([np.nanmean(pleas[num(s)]) for s in SCENTS])
    return gi, gp


def bandpower(eeg):
    f,p = welch(eeg, fs=FS, nperseg=min(512, eeg.shape[1]), axis=1)
    return np.log(np.concatenate([p[:,(f>=lo)&(f<hi)].mean(1) for lo,hi in BANDS])+1e-24)


def load_subjects():
    data={}
    with h5py.File(H5,'r') as f:
        for idx,key in enumerate(sorted(f.keys())):
            s=int(f[key]['subject'][()]); scent=ORDER[idx%30]
            X=bandpower(f[key]['eeg'][:].astype(np.float64))
            data.setdefault(s,{'X':[],'y':[]}); data[s]['X'].append(X); data[s]['y'].append(SCENTS.index(scent))
    for s in data: data[s]=(np.array(data[s]['X']), np.array(data[s]['y']))
    return data


def response_matrix(X, y, odors):
    n=len(odors); W=np.zeros((n,n)); ok=np.ones(n,bool)
    for oi,o in enumerate(odors):
        tr=np.isin(y,[x for x in odors if x!=o]); te=y==o
        if te.sum()<1 or tr.sum()<8: ok[oi]=False; continue
        Xtr=X[tr]; mu=Xtr.mean(0); sd=Xtr.std(0)+1e-8; Xtr=(Xtr-mu)/sd; xte=((X[te]-mu)/sd).mean(0)
        A=np.linalg.solve(Xtr.T@Xtr+ALPHA*np.eye(Xtr.shape[1]), Xtr.T); g=A.T@xte; ytr=y[tr]
        for jj,j in enumerate(odors):
            if j!=o: W[oi,jj]=g[ytr==j].sum()
    return W, ok


def _rho(W, ok, s):
    p=W@s; m=ok&np.isfinite(p)
    return spearmanr(p[m],s[m]).correlation if m.sum()>=5 else np.nan


def rowwise_spearman(P,T):
    Pr=np.apply_along_axis(rankdata,1,P); Tr=np.apply_along_axis(rankdata,1,T)
    Pc=Pr-Pr.mean(1,keepdims=True); Tc=Tr-Tr.mean(1,keepdims=True)
    return (Pc*Tc).sum(1)/(np.sqrt((Pc**2).sum(1)*(Tc**2).sum(1))+1e-12)


def main():
    gi, gp = load_ratings()
    print("[perfume] per-scent intensity / pleasantness (23-rater panel):")
    for i,s in enumerate(SCENTS): print(f"  {s:6s} intensity={gi[i]:+.2f}  pleasant={gp[i]:+.2f}")
    data = load_subjects()
    subs = sorted(data); print(f"\n[perfume] {len(subs)} subjects, {sum(len(data[s][1]) for s in subs)} trials, "
                               f"feat dim {data[subs[0]][0].shape[1]}, INTERLEAVED\n", flush=True)
    rng=np.random.default_rng(0); rand_full=zscore(rng.standard_normal(10))

    for name, odors in [('ALL 10', list(range(10))), ('DROP most-intense (No.4)', [i for i in range(10) if SCENTS[i]!='No.4'])]:
        n=len(odors)
        s_int=zscore(gi[odors]); s_ple=zscore(gp[odors]); s_rand=zscore(rand_full[odors])
        perms=np.array([rng.permutation(n) for _ in range(NPERM)])
        Ws=[response_matrix(data[s][0], data[s][1], odors) for s in subs]
        print(f"================  {name}  ================")
        def group(tag, s):
            real=np.nanmean([_rho(W,ok,s) for W,ok in Ws])
            permd=s[perms]; acc=np.zeros(NPERM); cnt=0
            for W,ok in Ws:
                m=ok&np.isfinite(W@s)
                if m.sum()<5: continue
                acc+=rowwise_spearman((permd@W.T)[:,m], permd[:,m]); cnt+=1
            gn=acc/max(cnt,1); p=(np.sum(gn>=real)+1)/(NPERM+1)
            print(f"  {tag:22s} rho={real:+.3f}  vs shuffle-text null p={p:.3f}  (null mean {gn.mean():+.3f}, 95% {np.percentile(gn,95):+.3f})", flush=True)
            return real,p
        group('INTENSITY (text axis)', s_int)
        group('pleasantness (control)', s_ple)
        group('RANDOM scalar (acid)', s_rand)
        # null-of-nulls for intensity
        sig=0; NR=300
        for _ in range(NR):
            rv=zscore(rng.standard_normal(n)); real=np.nanmean([_rho(W,ok,rv) for W,ok in Ws])
            pm=np.array([rng.permutation(n) for _ in range(1000)]); permd=rv[pm]; acc=np.zeros(1000); cnt=0
            for W,ok in Ws:
                m=ok&np.isfinite(W@rv)
                if m.sum()<5: continue
                acc+=rowwise_spearman((permd@W.T)[:,m],permd[:,m]); cnt+=1
            gn=acc/max(cnt,1); sig+=((np.sum(gn>=real)+1)/1001<0.05)
        print(f"  null-of-nulls: {sig}/{NR} random vectors reach p<.05 ({100*sig/NR:.0f}%; ~5% = no inflation)\n", flush=True)
    print("[read] POSITIVE = INTENSITY rho above shuffle-text null (p<.05), RANDOM acid not sig, ideally survives "
          "drop-outlier. Compare to Kato (Cyc-driven) and t7hj2 (clean). Caveats: panel-not-subject, per-scent, 3 reps.")


if __name__=='__main__':
    main()
