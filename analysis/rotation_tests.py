"""Rotation, mirroring and image-shape tests on the external photos. Diagnostic only."""
from common import *
np.set_printoptions(linewidth=200,precision=2,suppress=True)
d,P=web(); y=d.label.map(G.index).values; F=fnn(); S=svm(); w=d.img_w.values;h=d.img_h.values
def rep(n,X):
    f=F(X).argmax(1);s=S.predict(X); o=[n]
    for nm,p in(('FNN',f),('SVM',s)):
        o.append(f"{nm} all={np.mean(p==y):.3f} "+' '.join(f"{g}={np.mean(p[y==G.index(g)]==G.index(g)):.2f}" for g in ['call','mute','like','rock']))
    print(' | '.join(o))
rep('as reported',feat(P))
rep('mirrored',feat(np.stack([1-P[...,0],P[...,1]],-1)))
Q=px(P,w,h); rep('true pixel shape',feat(Q))
for ar in [(3,4),(4,3),(9,16),(16,9)]:
    rep(f'as if photo {ar[0]}:{ar[1]}',feat(Q/np.array(ar)))
c=y==0
print('--- rotate call photos (true shape), sign so that + tips little finger side outward/down')
# side of little finger relative to index: sign of pinkyMCP.x-indexMCP.x
sgn=np.sign(Q[:,17,0]-Q[:,5,0])
for a in range(-90,136,15):
    X=feat(np.stack([rot(Q[i:i+1],a*sgn[i])[0] for i in range(len(Q))]))
    p=F(X[c]);s=S.predict(X[c]); r=y==9; print(a,'call: FNN call',np.mean(p.argmax(1)==0).round(3),'rock',np.mean(p.argmax(1)==9).round(3),'SVM call',np.mean(s==0).round(3), '| rock photos FNN rock',np.mean(F(X[r]).argmax(1)==9).round(2),'as call',np.mean(F(X[r]).argmax(1)==0).round(2))
sc=S[0]; sv=S[-1]; V=sc.inverse_transform(sv.support_vectors_).reshape(-1,21,2); lab=np.repeat(range(10),sv.n_support_)
def desc(n,X):
    s=np.sign(X[:,17,0]-X[:,5,0]); 
    pal=ang(X,0,9)*s; lit=ang(X,17,20)*s; th=ang(X,0,4)*s
    print(n,len(X),'palm dir q',np.percentile(pal,[5,25,50,75,95]).round(),'little q',np.percentile(lit,[5,25,50,75,95]).round(),'thumb q',np.percentile(th,[5,25,50,75,95]).round(),'little pinned side frac',np.mean(np.abs(lit)>45).round(2))
W2=feat(P).reshape(-1,21,2)
for g in ['call','rock','mute','like','one','fist']:
    k=G.index(g); desc('HaGRID SV '+g,V[lab==k]); desc('webcam   '+g,W2[y==k])
print('webcam call per photo palm,little,thumb'); X=W2[c]; s=np.sign(X[:,17,0]-X[:,5,0])
for i,(a,b,t,p) in enumerate(zip(ang(X,0,9)*s,ang(X,17,20)*s,ang(X,0,4)*s,F(feat(P)[c]).argmax(1))): print(d.participant[c].iloc[i],round(a),round(b),round(t),G[p])
