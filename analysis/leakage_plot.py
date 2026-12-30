"""Accuracy under sample-level and subject-wise validation (from results/protocolBC_summary.csv). Not a figure in the paper."""
from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
s=pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results','protocolBC_summary.csv'))
fig,ax=plt.subplots(1,2,figsize=(7.2,3),sharey=True,dpi=300)
for a,(k,g,t,l) in zip(ax,[('B','subject_grouped','Large pool (11,772 subjects)','Grouped 5-fold'),('C','LOSO','Small pool (30 subjects)','LOSO')]):
    for off,sch,col,lab,mk in[(-.14,'sample','#eb6834','Sample-level 5-fold','s'),(.14,g,'#257de0',l,'o')]:
        r=s[s.setting.str.startswith(k)&(s.scheme==sch)].set_index('model').loc[['FNN','SVM','RF','kNN']]
        a.errorbar(np.arange(4)+off,r.acc_mean*100,yerr=r.acc_sd*100,fmt=mk,color=col,ms=6,capsize=3,lw=1.4,label=lab)
    a.set_xticks(range(4),['FNN','SVM','RF','kNN']);a.set_title(t,fontsize=10);a.grid(axis='y',color='#e6e6e6',lw=.7);a.set_axisbelow(True);a.legend(frameon=False,fontsize=8,loc='lower left');[a.spines[x].set_visible(False) for x in('top','right')]
ax[0].set_ylabel('Accuracy, % (mean ± SD)');ax[0].set_ylim(93.6,101);fig.tight_layout();fig.savefig(os.path.join(OUT_DIR,'leakage_protocols.png'))
