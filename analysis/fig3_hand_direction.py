"""Figure 3: hand direction and the call/rock error."""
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
fig=plt.figure(figsize=(9.6,6.2),dpi=200); gs=fig.add_gridspec(2,3,height_ratios=[1,1.15],hspace=.35)
draw(fig.add_subplot(gs[0,0]),wc,BLU,f'Our "call" photos\n(median of {sum(abs(lit[c])<=45)} upright photos)')
draw(fig.add_subplot(gs[0,1]),norm(K),ORG,'HaGRIDv2 "rock"\n(one training sample)')
draw(fig.add_subplot(gs[0,2]),norm(C),BLU,'HaGRIDv2 "call"\n(one training sample)')
ax=fig.add_subplot(gs[1,:])
ax.plot(T,o.FNN_call*100,color=BLU,lw=2,marker='o',ms=6,label='read as call');ax.plot(T,o.FNN_rock*100,color=ORG,lw=2,marker='o',ms=6,label='read as rock')
ax.text(T[-1]+2,o.FNN_call.iloc[-1]*100,'read as call',va='center',color=INK,fontsize=9);ax.text(T[-1]+2,o.FNN_rock.iloc[-1]*100,'read as rock',va='center',color=INK,fontsize=9)
ax.set_xlim(-4,156);ax.set_ylim(-4,104);ax.set_xticks(T);ax.set_xticklabels([f'{t}°' for t in T]);ax.set_ylabel('% of our 24 call photos',color=INK)
ax.set_xlabel('Direction of the little finger after rotating the landmarks (0° = up, 90° = sideways)',color=INK)
ax.set_title('Same photos, only rotated: the FNN changes from rock to call',loc='left',fontsize=11,color=INK)
ax.grid(axis='y',color='#e6e6e6',lw=.8);ax.set_axisbelow(True);[ax.spines[s].set_visible(False) for s in('top','right','left')];ax.tick_params(colors=MUT,length=0);ax.legend(frameon=False,loc='center left',bbox_to_anchor=(0.0,.5),fontsize=9)
fig.savefig(os.path.join(OUT_DIR,'fig3_hand_direction.png'),bbox_inches='tight',facecolor='white')
