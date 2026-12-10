"""Can we REMOVE perfume's time confound (CVCR-style) and recover valence? Recovery-vs-creation test.
Detrend features on acquisition position (lin+quad) per subject, then LOO-scent decode valence/intensity.
Compare: RAW vs CVCR-detrended vs WITHIN-run (the leakage-proof gold standard). Key caveat: position
correlates with pleasantness (0.486), so feature-detrending risks Hamdan-2023 confound-LEAKAGE -> a
CVCR 'valence recovery' must be checked against the within-run null, which no leakage can fake."""
import os, sys, numpy as np, h5py

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 2 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir)))
# -----------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(PROJECT_ROOT)
from perfume_intensity_text import (load_ratings, response_matrix, _rho, rowwise_spearman,
                                    SCENTS, ORDER, zscore, bandpower, H5, NPERM)
from scipy.stats import spearmanr

def load_with_pos():
    data={}
    with h5py.File(H5,'r') as f:
        for idx,key in enumerate(sorted(f.keys())):
            s=int(f[key]['subject'][()]); scent=ORDER[idx%30]; pos=idx%30
            X=bandpower(f[key]['eeg'][:].astype(np.float64))
            data.setdefault(s,{'X':[],'y':[],'p':[]})
            data[s]['X'].append(X); data[s]['y'].append(SCENTS.index(scent)); data[s]['p'].append(pos)
    return {s:(np.array(d['X']),np.array(d['y']),np.array(d['p'],float)) for s,d in data.items()}

def detrend_feats(X, pos):
    Z=np.vstack([np.ones_like(pos),pos,pos**2]).T
    return X - Z@np.linalg.lstsq(Z,X,rcond=None)[0]

def group(Ws, s, nperm=NPERM, seed=0):
    rng=np.random.default_rng(seed); n=len(s); perms=np.array([rng.permutation(n) for _ in range(nperm)])
    real=np.nanmean([_rho(W,ok,s) for W,ok in Ws]); permd=s[perms]; acc=np.zeros(nperm); cnt=0
    for W,ok in Ws:
        m=ok&np.isfinite(W@s)
        if m.sum()<5: continue
        acc+=rowwise_spearman((permd@W.T)[:,m],permd[:,m]); cnt+=1
    gn=acc/max(cnt,1); return real,(np.sum(gn>=real)+1)/(nperm+1)

def main():
    gi,gp=load_ratings(); data=load_with_pos(); subs=sorted(data)
    s_ple=zscore(gp); s_int=zscore(gi)
    print("[perfume CVCR] remove acquisition-time from features, then decode\n")

    for tag, detr in [('RAW (no deconfound)', False), ('CVCR: features detrended on position', True)]:
        Ws=[response_matrix(detrend_feats(X,p) if detr else X, y, list(range(10))) for X,y,p in (data[s] for s in subs)]
        rv,pv=group(Ws,s_ple); ri,pi=group(Ws,s_int)
        print(f"  {tag:38s}  pleasant rho={rv:+.3f} p={pv:.3f} | intensity rho={ri:+.3f} p={pi:.3f}")

    # gold standard: WITHIN-run (position ~ constant, leakage-proof)
    print("\n  WITHIN-run (leakage-proof gold standard, time held constant):")
    for name, tgt in [('pleasant', gp), ('intensity', gi)]:
        realS=[]
        for s in subs:
            X,y,p=data[s]; vals=[]
            for run in ([0,1,2,3,4],[5,6,7,8,9]):
                W,ok=response_matrix(X,y,run); vals.append(_rho(W,ok,zscore(np.array(tgt)[run])))
            realS.append(np.nanmean(vals))
        rng=np.random.default_rng(1); NP=3000; acc=np.zeros(NP); cnt=0; permA=np.array([rng.permutation(5) for _ in range(NP)])
        for s in subs:
            X,y,p=data[s]
            for run in ([0,1,2,3,4],[5,6,7,8,9]):
                W,ok=response_matrix(X,y,run); sv=zscore(np.array(tgt)[run]); m=ok&np.isfinite(W@sv)
                if m.sum()<4: continue
                permd=sv[permA]; acc+=rowwise_spearman((permd@W.T)[:,m],permd[:,m]); cnt+=1
        gn=acc/max(cnt,1); rm=np.nanmean(realS)
        print(f"    {name:10s} within-run rho={rm:+.3f}  p={(np.sum(gn>=rm)+1)/(NP+1):.3f}")
    print("\n[read] If CVCR 'recovers' pleasant but WITHIN-run pleasant stays null -> the CVCR bump is "
          "confound-LEAKAGE (position corr pleasant 0.486), NOT valence. Deconfounding removes time; it "
          "cannot create a valence signal that within-run shows is absent.")

if __name__=='__main__':
    main()
