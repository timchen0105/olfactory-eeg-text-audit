"""Is the perfume PLEASANTNESS alignment real valence, or the run/position (time) confound?
Spearman(position, pleasant)=0.486; run1(idx0-4)=unpleasant, run2(idx5-9)=pleasant.
Tests: (1) partial out acquisition position; (2) WITHIN-run LOO-scent (run held constant)."""
import os, sys, numpy as np

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 2 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir)))
# -----------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
from perfume_intensity_text import (load_subjects, load_ratings, response_matrix, _rho,
                                     rowwise_spearman, SCENTS, ORDER, zscore, NPERM)
from scipy.stats import spearmanr, rankdata
import numpy as np

POS = np.array([np.mean([i for i,o in enumerate(ORDER) if o==s]) for s in SCENTS])

def partial_rho(W, ok, s, ctrl):
    p=W@s; m=ok&np.isfinite(p)
    if m.sum()<5: return np.nan
    def resid(v):
        r=rankdata(v[m]); c=rankdata(ctrl[m]); A=np.column_stack([np.ones_like(c),c])
        return r-A@np.linalg.lstsq(A,r,rcond=None)[0]
    return spearmanr(resid(p),resid(s)).correlation

def group_p(Ws, s, ctrl=None, nperm=NPERM, seed=0):
    rng=np.random.default_rng(seed); n=len(s); perms=np.array([rng.permutation(n) for _ in range(nperm)])
    if ctrl is None:
        real=np.nanmean([_rho(W,ok,s) for W,ok in Ws])
    else:
        real=np.nanmean([partial_rho(W,ok,s,ctrl) for W,ok in Ws])
    permd=s[perms]; acc=np.zeros(nperm); cnt=0
    for W,ok in Ws:
        m=ok&np.isfinite(W@s)
        if m.sum()<5: continue
        if ctrl is None:
            acc+=rowwise_spearman((permd@W.T)[:,m],permd[:,m])
        else:
            # partial control out of both sides under each perm
            cm=rankdata(ctrl[m]); A=np.column_stack([np.ones_like(cm),cm]); H=A@np.linalg.pinv(A)
            Pp=(permd@W.T)[:,m]; Tt=permd[:,m]
            Pr=np.apply_along_axis(rankdata,1,Pp)-((np.apply_along_axis(rankdata,1,Pp))@H.T)
            Tr=np.apply_along_axis(rankdata,1,Tt)-((np.apply_along_axis(rankdata,1,Tt))@H.T)
            Pc=Pr-Pr.mean(1,keepdims=True); Tc=Tr-Tr.mean(1,keepdims=True)
            acc+=(Pc*Tc).sum(1)/(np.sqrt((Pc**2).sum(1)*(Tc**2).sum(1))+1e-12)
        cnt+=1
    gn=acc/max(cnt,1); return real,(np.sum(gn>=real)+1)/(nperm+1)

def main():
    gi,gp=load_ratings(); data=load_subjects(); subs=sorted(data)
    print(f"[perfume confound check] {len(subs)} subjects\n")

    # ---- (1) whole-set, partial out position ----
    Ws=[response_matrix(data[s][0],data[s][1],list(range(10))) for s in subs]
    s_ple=zscore(gp); s_int=zscore(gi); pos=zscore(POS)
    r,p=group_p(Ws,s_ple); print(f"pleasantness (raw)              rho={r:+.3f}  p={p:.3f}")
    r,p=group_p(Ws,s_ple,ctrl=pos); print(f"pleasantness | position (partial) rho={r:+.3f}  p={p:.3f}   <== does valence survive removing time?")
    r,p=group_p(Ws,s_int,ctrl=pos); print(f"intensity   | position (partial) rho={r:+.3f}  p={p:.3f}")
    r,p=group_p(Ws,pos); print(f"position itself (EEG->time)      rho={r:+.3f}  p={p:.3f}   <== how strong is the time signal")

    # ---- (2) WITHIN-run LOO-scent (run held constant: run1=idx0-4, run2=idx5-9) ----
    print("\nWITHIN-run LOO-scent (5 scents each, run/time held constant):")
    for tgt_name, tgt in [('pleasantness', gp), ('intensity', gi)]:
        realS=[];
        for s in subs:
            X,y=data[s]; vals=[]
            for run in ([0,1,2,3,4],[5,6,7,8,9]):
                W,ok=response_matrix(X,y,run); sv=zscore(np.array(tgt)[run])
                vals.append(_rho(W,ok,sv))
            realS.append(np.nanmean(vals))
        realS=np.array(realS,float)
        # shuffle-text null within run, pooled
        rng=np.random.default_rng(1); NP=3000; null=np.zeros(NP)
        Wruns={s:[response_matrix(*data[s],run) for run in ([0,1,2,3,4],[5,6,7,8,9])] for s in subs}
        permA=np.array([rng.permutation(5) for _ in range(NP)])
        acc=np.zeros(NP); cnt=0
        for s in subs:
            for ri,run in enumerate([[0,1,2,3,4],[5,6,7,8,9]]):
                W,ok=Wruns[s][ri]; sv=zscore(np.array(tgt)[run]); m=ok&np.isfinite(W@sv)
                if m.sum()<4: continue
                permd=sv[permA]; acc+=rowwise_spearman((permd@W.T)[:,m],permd[:,m]); cnt+=1
        gn=acc/max(cnt,1); realm=np.nanmean(realS); pv=(np.sum(gn>=realm)+1)/(NP+1)
        print(f"  {tgt_name:12s} within-run rho={realm:+.3f}  vs shuffle null p={pv:.3f}  (>0 subj {int((realS>0).sum())}/{len(realS)})")
    print("\n[read] if pleasantness|position and WITHIN-run pleasantness both collapse to ~0/ns, the "
          "perfume 'valence alignment' is the RUN/TIME confound (run1=unpleasant, run2=pleasant), not valence.")

if __name__=='__main__':
    main()
