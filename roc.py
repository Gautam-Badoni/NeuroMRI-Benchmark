from pathlib import Path
import pandas as pd, numpy as np,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
base=Path(__file__).parent
d=pd.read_csv(base/'runs/final_cbam_test_verified/predictions.csv')
fig,ax=plt.subplots(figsize=(4.4,2.95))
for i,c in enumerate(d.filter(regex='^prob_')):
 y=d.true_label.to_numpy()==i
 scores=d[c].to_numpy()
 ix=np.argsort(-scores)
 end=np.r_[np.diff(scores[ix])!=0,True]
 x=np.r_[0,(~y[ix]).cumsum()[end]/(~y).sum()]
 t=np.r_[0,y[ix].cumsum()[end]/y.sum()]
 print(c,round(np.trapezoid(t,x),5),t[x<=.01].max())
 color={0:'#a64300',1:'#5d4391',2:'#006798'}.get(i,'#85898c')
 ax.step(x,t,where='post',label={0:'AD Mild',1:'AD Moderate',2:'AD Very Mild',3:'Other 7 classes'}.get(i),lw=1.4 if i<3 else .85,color=color,ls={0:'--',1:':',2:'-'}.get(i,'-'),zorder=5-i)
ax.set(xlim=(0,.1),ylim=(.4,1.012),xlabel='False positive rate',ylabel='True positive rate')
ax.grid(alpha=.2);ax.legend(loc='lower right',fontsize=9,frameon=False)
fig.tight_layout(pad=.35);fig.savefig(base/'roc.png',dpi=360)
