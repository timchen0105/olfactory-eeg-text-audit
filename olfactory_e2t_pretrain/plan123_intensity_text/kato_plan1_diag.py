"""
PLAN 1 diagnostic: is the with-Cyc EEG->text-valence 'significance' (a) genuinely the valence axis,
or (b) a generic geometry artifact where ANY per-odor vector looks significant, and (c) purely the
single Cyc intensity outlier? Runs on the decisive late windows.
  * valence-text rho + shuffle-text p   (reproduce)
  * intensity-axis rho + shuffle-text p  (all-10 and drop-Cyc)
  * NULL-OF-NULLS: 500 random per-odor vectors, each with its own shuffle-text p -> what fraction
    reach p<.05? If ~5% -> valence-text (p<.01) is genuinely special; if high -> geometry inflates all.
  * correlation of text-valence score with panel intensity (confirms valence==intensity via Cyc).
"""
import os, sys, numpy as np

# --- portable project root ---------------------------------------------------
# The analysis scripts need to find the datasets. Point $OLFEEG_ROOT at the tree that
# contains raw_data/ and data/ (see README.md); otherwise it defaults to the supplement
# root, which is 2 level(s) above this file.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.environ.get(
    'OLFEEG_ROOT', os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir, os.pardir)))
# -----------------------------------------------------------------------------
sys.path.insert(0, SCRIPT_DIR)
import kato_plan1_valence as P
from scipy.stats import spearmanr, rankdata
from joblib import Parallel, delayed

def zscore(v): v=np.asarray(v,float); return (v-v.mean())/(v.std()+1e-12)

def rho_and_p(Ws, s, nperm=5000, seed=1):
    rng=np.random.default_rng(seed); n=len(s)
    real=np.nanmean([P._rho(W,ok,s) for W,ok in Ws])
    perms=np.array([rng.permutation(n) for _ in range(nperm)])
    gn=np.zeros(nperm); cnt=0
    for W,ok in Ws:
        m=ok & np.isfinite(W@s)
        if m.sum()<5: continue
        Pp=(s[perms]@W.T)[:,m]; T=s[perms][:,m]
        Pr=np.apply_along_axis(rankdata,1,Pp); Tr=np.apply_along_axis(rankdata,1,T)
        Pc=Pr-Pr.mean(1,keepdims=True); Tc=Tr-Tr.mean(1,keepdims=True)
        gn+=(Pc*Tc).sum(1)/(np.sqrt((Pc**2).sum(1)*(Tc**2).sum(1))+1e-12); cnt+=1
    gn/=max(cnt,1)
    return real, (np.sum(gn>=real)+1)/(nperm+1)

def main():
    subs=P.list_subjects()
    grp_ple=np.nanmean(P.h5r('Kato_et_al/ProcData/Perception/RawData/pleasantness_duringEEG.mat','percep'),0)
    grp_int=np.nanmean(P.h5r('Kato_et_al/ProcData/Perception/RawData/intensity.mat','percep'),0)
    from sentence_transformers import SentenceTransformer
    enc=SentenceTransformer('all-MiniLM-L6-v2',device='cpu')
    emb=enc.encode([P.DESC[a] for a in P.ODOR_ABBR],normalize_embeddings=True).astype(np.float64)
    s_val=zscore(emb@P.sbert_axis(enc))
    print("[text-valence vs panel INTENSITY] Spearman = %.3f  (if strongly NEGATIVE, valence axis IS the intensity/Cyc axis)"
          % spearmanr(s_val,grp_int).correlation)

    R=Parallel(n_jobs=min(16,len(subs)))(delayed(P.load_subject)(s) for s in subs)
    feats={s:(d,y) for s,d,y in R}

    for wk in ['700_1200','500_1000']:
        print(f"\n================ window {wk} ================")
        for name,odors in [('ALL 10',list(range(10))),('DROP Cyc',[i for i in range(10) if i!=8])]:
            Ws=[P.response_matrix(feats[s][0][wk],feats[s][1],odors) for s in subs]
            sv=zscore(s_val[odors]); si=zscore(grp_int[odors]); sp=zscore(grp_ple[odors])
            rv,pv=rho_and_p(Ws,sv); ri,pi=rho_and_p(Ws,si); rp,pp=rho_and_p(Ws,sp)
            # null-of-nulls: 300 random vectors
            rng=np.random.default_rng(7); sigcount=0; NR=300; rr=[]
            for _ in range(NR):
                rvec=zscore(rng.standard_normal(len(odors)))
                r_,p_=rho_and_p(Ws,rvec,nperm=1000,seed=int(rng.integers(1e6)))
                rr.append(r_); sigcount+=(p_<0.05)
            print(f"  [{name:8s}] valence-text rho={rv:+.3f} p={pv:.3f} | intensity rho={ri:+.3f} p={pi:.3f} | "
                  f"panelPle rho={rp:+.3f} p={pp:.3f}")
            print(f"             null-of-nulls: {sigcount}/{NR} random vectors reach p<.05 "
                  f"({100*sigcount/NR:.0f}%; ~5% = no inflation) | mean|rand rho|={np.mean(np.abs(rr)):.3f}")

if __name__=='__main__':
    main()
