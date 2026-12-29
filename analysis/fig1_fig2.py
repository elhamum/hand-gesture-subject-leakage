"""Figure 1 (leakage, from results/protocolBC_summary.csv) and Figure 2 (external confusion matrix, needs the external records)."""
from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
s=pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','protocolBC_summary.csv'))
fig,ax=plt.subplots(1,2,figsize=(7.2,3),sharey=True,dpi=300)
for a,(k,g,t,l) in zip(ax,[('B','subject_grouped','Large pool (11,772 subjects)','Grouped 5-fold'),('C','LOSO','Small pool (30 subjects)','LOSO')]):
    for off,sch,col,lab,mk in[(-.14,'sample','#eb6834','Sample-level 5-fold','s'),(.14,g,'#257de0',l,'o')]:
        r=s[s.setting.str.startswith(k)&(s.scheme==sch)].set_index('model').loc[['FNN','SVM','RF','kNN']]
        a.errorbar(np.arange(4)+off,r.acc_mean*100,yerr=r.acc_sd*100,fmt=mk,color=col,ms=6,capsize=3,lw=1.4,label=lab)
    a.set_xticks(range(4),['FNN','SVM','RF','kNN']);a.set_title(t,fontsize=10);a.grid(axis='y',color='#e6e6e6',lw=.7);a.set_axisbelow(True);a.legend(frameon=False,fontsize=8,loc='lower left');[a.spines[x].set_visible(False) for x in('top','right')]
ax[0].set_ylabel('Accuracy, % (mean ± SD)');ax[0].set_ylim(93.6,101);fig.tight_layout();fig.savefig(os.path.join(OUT_DIR,'fig1_leakage.png'))
d,P=web();y=d.label.map(G.index).values;f=fnn()(feat(P)).argmax(1);cm=np.zeros((10,10),int);np.add.at(cm,(y,f),1);print((f==y).mean());print(cm)
fig,a=plt.subplots(figsize=(4.8,4.4),dpi=300);n=cm/cm.sum(1,keepdims=True);a.imshow(n,cmap='Blues',vmin=0,vmax=1)
for i in range(10):
    for j in range(10):
        if cm[i,j]: a.text(j,i,cm[i,j],ha='center',va='center',fontsize=8,color='white' if n[i,j]>.55 else '#1f1f1f')
a.set_xticks(range(10),G,rotation=45,ha='right');a.set_yticks(range(10),G);a.set_xlabel('Predicted gesture');a.set_ylabel('Performed gesture');fig.tight_layout();fig.savefig(os.path.join(OUT_DIR,'fig2_confusion_external.png'))
