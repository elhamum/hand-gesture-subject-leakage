"""Little finger set to horizontal, and hand-shape measures for the confused pairs. Diagnostic only."""
from common import *
d,P=web(); y=d.label.map(G.index).values; F=fnn(); S=svm(); w=d.img_w.values;h=d.img_h.values
Q=px(P,w,h); sgn=np.sign(Q[:,17,0]-Q[:,5,0]); c=y==0
# call: put little finger exactly sideways (90 deg) - target set by gesture, not by score
lit=ang(Q,17,20)*sgn
X=feat(np.stack([rot(Q[i:i+1],(90-lit[i])*sgn[i])[0] for i in range(len(Q))]))
f=F(X[c]).argmax(1);s=S.predict(X[c]); print('little finger set to 90deg: FNN',np.mean(f==0),'SVM',np.mean(s==0),[ (p,G[a]) for p,a in zip(d.participant[c],f) if a])
r=y==9; f=F(X[r]).argmax(1); print('rock same: FNN rock',np.mean(f==9),'call',np.mean(f==0))
for g in ['mute','like']:
    m=y==G.index(g); print('sweep',g)
    for a in range(-90,91,15):
        X=feat(np.stack([rot(Q[i:i+1],a*sgn[i])[0] for i in range(len(Q))])); f=F(X[m]).argmax(1); print(a,'FNN',np.mean(f==y[m]).round(2),'SVM',np.mean(S.predict(X[m])==y[m]).round(2),pd.Series([G[i] for i in f]).value_counts().to_dict())
sc=S[0]; sv=S[-1]; V=sc.inverse_transform(sv.support_vectors_).reshape(-1,21,2); lab=np.repeat(range(10),sv.n_support_)
W2=feat(P).reshape(-1,21,2)
D=lambda X,a,b:np.linalg.norm(X[:,a]-X[:,b],axis=1)
def shape(X):
    pal=D(X,0,9); return pd.DataFrame(dict(thumbTip_to_indexMCP=D(X,4,5)/pal,thumbTip_to_midPIP=D(X,4,10)/pal,index_len=D(X,5,8)/pal,mid_tip_wrist=D(X,12,0)/pal,pinky_tip_wrist=D(X,20,0)/pal,palm_w_h=D(X,5,17)/pal,index_dir=np.abs(ang(X,5,8)),thumb_up=np.abs(ang(X,2,4))))
fw=F(feat(P)).argmax(1)
for g,o in [('mute','one'),('like','fist'),('call','rock')]:
    k,j=G.index(g),G.index(o)
    print('\n',g,'vs',o,'(medians)'); print(pd.DataFrame({'HaG '+g:shape(V[lab==k]).median(),'HaG '+o:shape(V[lab==j]).median(),'web '+g+' ok':shape(W2[(y==k)&(fw==k)]).median(),'web '+g+' as '+o:shape(W2[(y==k)&(fw==j)]).median(),'web '+o:shape(W2[y==j]).median()}).round(2))
    print({p:[G[a] for a in fw[(y==k)&(d.participant==p).values]] for p in d.participant.unique()})
