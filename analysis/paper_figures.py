"""Figures 1 and 2 of the paper, and the rotation sweep behind Figure 2 (call_rotation_sweep.csv)."""
from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d,P=web(); y=d.label.map(G.index).values; F=fnn(); S=svm(); w=d.img_w.values;h=d.img_h.values
ORG,BLU,INK,MUT='#eb6834','#257de0','#1f1f1f','#6b6b6b'
Q=px(P,w,h); c=y==0; sgn=np.sign(Q[:,17,0]-Q[:,5,0]); lit=ang(Q,17,20)*sgn; idx=np.where(c)[0]
def setto(t): return feat(np.stack([rot(Q[i:i+1],(t-lit[i])*sgn[i])[0] for i in idx]))
T=np.arange(0,136,15); rows=[]
for t in T:
    X=setto(t); f=F(X).argmax(1); s=S.predict(X); rows.append([t,np.mean(f==0),np.mean(f==9),np.mean(s==0),np.mean(s==9)])
o=pd.DataFrame(rows,columns=['little_finger_angle','FNN_call','FNN_rock','SVM_call','SVM_rock']); print(o.round(3))
o.round(4).to_csv(os.path.join(OUT_DIR,'call_rotation_sweep.csv'),index=False)
sc=S[0]; sv=S[-1]; V=sc.inverse_transform(sv.support_vectors_).reshape(-1,21,2); lab=np.repeat(range(10),sv.n_support_)
CH=[[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[0,17]]
def norm(H): # right-hand side view, unit palm
    H=H-H[0]; 
    if H[17,0]<H[5,0]: H=H*[-1,1]
    return H/np.linalg.norm(H[9])
def draw(ax,H,col,title):
    for ch in CH: ax.plot(H[ch,0],H[ch,1],color=col,lw=2,solid_capstyle='round')
    ax.plot(H[:,0],H[:,1],'o',ms=4,color=col,mec='white',mew=.8); ax.set_aspect('equal'); ax.set_xlim(-1.35,1.35);ax.set_ylim(0.35,-2.1); ax.axis('off'); ax.set_title(title,fontsize=10,color=INK)
wc=np.median([norm(Q[i]) for i in idx if abs(lit[i])<=45],0)
C=V[lab==0]; a=np.abs(ang(C,17,20)); # typical HaGRID call: the real sample whose angle is the median
C=C[np.argsort(np.abs(a-np.median(a)))[0]]; print('HaG call median |angle|',np.median(a),'web',np.median(np.abs(lit[c])))
K=V[lab==9]; ar=np.abs(ang(K,17,20)); K=K[np.argsort(np.abs(ar-np.median(ar)))[0]]
plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5})
# Figure 1
f=F(feat(P)).argmax(1);cm=np.zeros((10,10),int);np.add.at(cm,(y,f),1);print('acc',(f==y).mean(),cm[0])
fig,a=plt.subplots(figsize=(3.2,3.1),dpi=600);n=cm/cm.sum(1,keepdims=True);a.imshow(n,cmap='Blues',vmin=0,vmax=1)
for i in range(10):
    for j in range(10):
        if cm[i,j]: a.text(j,i,cm[i,j],ha='center',va='center',fontsize=7,color='white' if n[i,j]>.55 else INK)
a.set_xticks(range(10),G,rotation=45,ha='right');a.set_yticks(range(10),G);a.set_xlabel('Predicted gesture');a.set_ylabel('Performed gesture');fig.tight_layout();fig.savefig(os.path.join(OUT_DIR,'Figure_1.png'));plt.close(fig)
# Figure 2 (one column wide)
fig=plt.figure(figsize=(3.2,3.25),dpi=600); gs=fig.add_gridspec(2,3,height_ratios=[1,1.75],hspace=.22,wspace=.05)
for k,(H,col,t) in enumerate([(wc,BLU,f'(a) External\n"call"'),(norm(K),ORG,'(b) HaGRIDv2\n"rock"'),(norm(C),BLU,'(c) HaGRIDv2\n"call"')]):
    q=fig.add_subplot(gs[0,k]); draw(q,H,col,''); q.set_xlim(-1.6,1.3); [(l.set_linewidth(1.3),l.set_markersize(2.6),l.set_markeredgewidth(.4),l.set_clip_on(False)) for l in q.lines]; q.set_title(t,fontsize=8,color=INK)
ax=fig.add_subplot(gs[1,:]); ax.set_title('(d)',loc='left',fontsize=8,color=INK)
for col,m,lab in((BLU,'o','call'),(ORG,'s','rock')):
    v=o['FNN_'+lab]*100; ax.plot(T,v,color=col,lw=1.6,marker=m,ms=4.5); ax.text(75,v.iloc[5]+(-9 if lab=='call' else 7),f'classified as "{lab}"',va='center',color=INK,fontsize=7.5)
ax.set_xlim(-4,139);ax.set_ylim(-4,104);ax.set_xticks(T[::2]);ax.set_xticklabels([f'{t}°' for t in T[::2]]);ax.set_ylabel('External "call" photos, %')
ax.set_xlabel('Little-finger direction after rotation')
ax.grid(axis='y',color='#e6e6e6',lw=.6);ax.set_axisbelow(True);[ax.spines[s].set_visible(False) for s in('top','right')]
fig.savefig(os.path.join(OUT_DIR,'Figure_2.png'),bbox_inches='tight',facecolor='white')
