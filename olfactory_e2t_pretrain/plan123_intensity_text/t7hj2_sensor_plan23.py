"""
SENSOR-SPACE replication of Plan 3 (intensity-text retrieval) + Plan 2 (zero-shot to unseen odorant)
on t7hj2, using RAW SCALP EEG instead of the 4 source-space OB/piriform ROI channels.
====================================================================================================
Why: the source-ROI Plan 2/3 (45 subj) vs sensor-EEG Kato/perfume is a feature-space mismatch. This
re-runs t7hj2 on pure scalp EEG so ALL datasets use raw sensor EEG. Raw BDF exists for only ~16 subj
(SL20_01..19) => lower power than the 45-subj source version (expect same DIRECTION, weaker p).
Reuses run_subject from the source-space scripts (they take precomputed features), only the loader
changes: MNE BDF -> scalp channels -> band-power. Ratings matched to acquisition index via source_data.
"""
import os, glob, re, json, warnings, numpy as np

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
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mne
from scipy.io import loadmat
from scipy.signal import welch
from scipy.stats import ttest_rel, ttest_1samp
from t7hj2_intensity_text import run_subject as run3, LADDER, NRUNG
from t7hj2_plan2_loodor import run_subject as run2, CODEMAP
from sentence_transformers import SentenceTransformer

D = 'raw_data/external_olfactory/lundstrom_t7hj2'
BANDS = [(1,4),(4,8),(8,13),(13,30),(30,50),(50,90)]; CODES=[1,2,4,8,16,32,64]; TMIN,TMAX=-0.5,2.0

def is_scalp(ch):
    c=ch.upper(); return not (c.startswith(('BL','BR','MSTD','HL','VLD','EXG','STATUS')))

def load_ratings(sid):
    p=os.path.join(D,'data',str(sid),'source_data.mat')
    if not os.path.exists(p): return None
    m=loadmat(p,squeeze_me=True,struct_as_record=False)['source_data_ROI']; ti=np.asarray(m.trialinfo,float)
    return {int(a):(float(r),int(c)) for c,a,r in zip(ti[:,0],ti[:,1],ti[:,2])}

def bandpower(X, fs):
    out=[]
    for x in X:
        f,p=welch(x,fs=fs,nperseg=min(512,x.shape[1]),axis=1)
        out.append(np.log(np.concatenate([p[:,(f>=lo)&(f<hi)].mean(1) for lo,hi in BANDS])+1e-24))
    return np.stack(out)

def load_sensor():
    bdfs=sorted(glob.glob(os.path.join(D,'Raw_eeg*','SL20_*.bdf')))
    print(f"[sensor] {len(bdfs)} raw BDF files", flush=True)
    DATA={}
    for bp_ in bdfs:
        sid=int(re.search(r'SL20_(\d+)',bp_).group(1)); ratings=load_ratings(sid)
        if ratings is None: continue
        raw=mne.io.read_raw_bdf(bp_,preload=True,verbose='ERROR')
        raw.filter(1.,100.,verbose='ERROR'); raw.notch_filter(50.,verbose='ERROR')
        ev=mne.find_events(raw,stim_channel='Status',verbose='ERROR'); ev=ev[np.isin(ev[:,2]&0xFF,CODES)]; ev[:,2]=ev[:,2]&0xFF
        acq=np.arange(1,len(ev)+1)
        ep=mne.Epochs(raw,ev,tmin=TMIN,tmax=TMAX,baseline=None,preload=True,verbose='ERROR',on_missing='ignore')
        if len(ep)!=len(ev): acq=acq[ep.selection]
        keep=np.array([a in ratings for a in acq])
        if keep.sum()<40: print(f"  subj {sid}: {keep.sum()} matched -> skip",flush=True); del raw,ep; continue
        scalp=[i for i,c in enumerate(ep.ch_names) if is_scalp(c)]
        X=ep.get_data()[keep][:,scalp,:]; a_ok=acq[keep]
        r=np.array([ratings[a][0] for a in a_ok],float); cond=np.array([ratings[a][1] for a in a_ok],int)
        od=np.array([CODEMAP.get(c,-1) for c in cond]); idx=a_ok.astype(float)
        ok=(od>=0)&np.isfinite(r)
        F=bandpower(X[ok],raw.info['sfreq']); r,od,idx=r[ok],od[ok],idx[ok]
        o=np.argsort(idx); DATA[sid]=(F[o],r[o],od[o],idx[o])
        print(f"  subj {sid:>2d}: n={ok.sum():3d} trials, {len(scalp)} scalp ch, feat {F.shape[1]}",flush=True)
        del raw,ep,X
    return DATA

def col(res,k): return np.array([o[k] for o in res.values()],float)
def line(res,k,nullk='null_rho'):
    v=col(res,k); vv=v[np.isfinite(v)]; nul=col(res,nullk)
    pv=ttest_rel(v,nul,nan_policy='omit').pvalue; p0=ttest_1samp(vv,0).pvalue
    return f"{k:16s}{vv.mean():>+9.3f}{int((vv>0).sum()):>5d}{pv:>10.4f}{p0:>9.4f}"

def main():
    enc=SentenceTransformer('all-MiniLM-L6-v2',device='cpu')
    E_text=enc.encode(LADDER,normalize_embeddings=True).astype(np.float64)
    axis=E_text[-1]-E_text[0]; axis/=np.linalg.norm(axis)
    E_rand=np.random.default_rng(1).standard_normal((NRUNG,384)); E_rand/=np.linalg.norm(E_rand,axis=1,keepdims=True)
    DATA=load_sensor(); subs=sorted(DATA)
    print(f"\n[sensor-space t7hj2] {len(subs)} subjects (raw scalp EEG)\n", flush=True)

    print("========== PLAN 3 (within-subject intensity-text retrieval) ==========")
    for split in ['cv','detrend','timeblock']:
        res={s:o for s,o in (run3(s,*DATA[s][:2],DATA[s][3],E_text,E_rand,axis,splits=split) for s in subs)}
        print(f"-- split={split} (n={len(res)}) --   target  meanRho  >0  vsNull_p   vs0_p")
        for k in ['numeric_rho','text_axis_rho','text_rho','rand_rho','shuftext_rho']: print("   "+line(res,k))

    print("\n========== PLAN 2 (zero-shot to UNSEEN odorant, WITHIN-held-odorant) ==========")
    for air,detr in [(True,False),(True,True)]:
        res={s:o for s,o in (run2(s,DATA[s][0],DATA[s][1],DATA[s][2],DATA[s][3],E_text,E_rand,axis,air,detr) for s in subs) if o is not None}
        tag=('air-in-train'+('+detrend' if detr else ''))
        print(f"-- {tag} (n={len(res)}) --   target  meanRho  >0  vsNull_p   vs0_p")
        for k in ['w_numeric_rho','w_text_axis_rho','w_text_rho','w_shuftext_rho']: print("   "+line(res,k,'w_null_rho'))
    print("\n[read] compare to SOURCE-space (45 subj): Plan3 numeric CV +0.080/detrend +0.060; Plan2 within numeric "
          "+0.126/detrend +0.084. Sensor n~16 => weaker p expected; SAME sign/direction => not a source artifact.")

if __name__=='__main__':
    main()
