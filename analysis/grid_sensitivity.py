"""Sensitivity of the leakage grid to draws of people and to single people, and pooled accuracies of Table 5.
Added after the grid results were known. Usage: python grid_sensitivity.py <units folder> <tables folder> <out.csv>"""
import numpy as np,pandas as pd,glob
import os,sys
UNITS,T,OUT=sys.argv[1:4]   # folder with grid_*.npz and t5_C_FNN_loso.npz, folder with the result tables, output csv
T=T.rstrip('/')+'/'
g=pd.concat([pd.read_csv(T+'grid_gap_normalised.csv'),pd.read_csv(T+'grid_gap_rf_100_trees.csv')])
R={}; loso=None
for f in glob.glob(UNITS+'/*.npz'):
    z=np.load(f)
    if 'ok' in z.files:
        if f.endswith('t5_C_FNN_loso.npz'): loso=z
        continue
    if '_raw_' in f or '_mean' in f: continue
    n,k=z['n'],z['k']; q=int(n.max()); N=int((n[0]>0).sum()); a,b=k[:,0].sum()/n.sum()*100,k[:,1].sum()/n.sum()*100
    m=g[(g.people==N)&(g.samples_per_person==q)&(abs(g.acc_sample-a)<1e-9)&(abs(g.acc_subject-b)<1e-9)]
    assert len(m)==1,(N,q,len(m)); assert abs(m.gap.iloc[0]-(a-b))<1e-9
    R[m.model.iloc[0],N,q]=(n,k[:,0]-k[:,1])
print(len(R))
rng=np.random.default_rng(42); P=63; B=2000
con={'a':[((N,320),(N,20)) for N in (15,30,60)],'b':[((60,q),(15,q)) for q in (20,80,320)],'c':[((15,80),(60,20)),((15,320),(60,80))]}
out=[]
for m in ('FNN','SVM','RF','kNN'):
    for c,prs in con.items():
        def val(w,reps):
            v=[]
            for x,y in prs:
                g_=[]
                for (N,q) in (x,y):
                    n,d=R[m,N,q]; r=reps[N]; g_.append((d[r]@w).sum()/(n[r]@w).sum()*100)
                v.append(g_[0]-g_[1])
            return np.mean(v)
        nr={N:len(R[m,N,20][0]) for N in (15,30,60)}; full={N:np.arange(nr[N]) for N in nr}
        pt=val(np.ones(P),full)
        bt=[]
        for _ in range(B):
            w=np.bincount(rng.integers(0,P,P),minlength=P); bt.append(val(w,{N:rng.integers(0,nr[N],nr[N]) for N in nr}))
        lo,hi=np.percentile(bt,[2.5,97.5])
        jk=[val((np.arange(P)!=i).astype(float),full) for i in range(P)]
        used={N for p in prs for N,_ in p}; rr=min(nr[N] for N in used)
        per=[val(np.ones(P),{N:np.array([r]) for N in nr}) for r in range(rr)]
        out.append(dict(model=m,contrast=c,estimate=pt,people_and_draws_lo=lo,people_and_draws_hi=hi,draws=rr,draw_min=min(per),draw_max=max(per),draws_same_sign=sum(np.sign(per)==np.sign(pt)),leave_one_person_min=min(jk),leave_one_person_max=max(jk)))
o=pd.DataFrame(out); o.to_csv(OUT,index=False); print(o.round(2).to_string())
s=pd.Series(loso['ok']).groupby(loso['fold']).mean()*100; print(len(s),s.mean(),s.std(),s.median(),s.min(),(loso['ok'].mean()*100))
t=pd.read_csv(T+'table5_gap_ci.csv'); a=t.sample_level; 
for _,r in t.iterrows():
    k=r.samples*r.sample_level/100; S=round(k)/r.samples*100; print(r.protocol,r.model,'pooled',round(S,3),round(S-r.gap_pooled,3),'k',round(k,2),'person',round(r.subject_wise+r.gap_person_mean,3) if r.protocol=='C' else '', *[round(r[c],3) for c in ('gap_pooled','pooled_lo','pooled_hi','gap_person_mean','person_lo','person_hi')])
