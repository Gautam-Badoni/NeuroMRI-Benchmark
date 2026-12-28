from pathlib import Path
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter
p=Path(__file__).resolve().parent
data=pd.read_csv(p/'newres/paired_validation.csv')
data=data[data.model=='cbam_minus_plain_pp'].set_index('metric')
fig,ax=plt.subplots(figsize=(3.48,1.38))
fig.subplots_adjust(left=.185,bottom=.36,right=.944,top=.83)
ax.axvline(0,color='#505761',lw=.8)
for offset,metric,color,sym,label in [(.11,'val_accuracy','#00607e','o','Accuracy'),(-.11,'val_macro_f1','#ad4011','D','Macro-F1')]:
 for i,seed in enumerate(['42','43','44']):
  x=data.loc[metric,'seed'+seed]
  ax.plot([0,x],[2-i+offset]*2,color=color,lw=1.1)
  ax.plot(x,2-i+offset,marker=sym,ms=4,color=color,label=label if i==0 else None)
ax.set_yticks([2,1,0],['Seed 42','Seed 43','Seed 44'])
ax.set_xlim(-.215,.115)
ax.set_xticks([-.2,-.15,-.1,-.05,0,.05,.10])
ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax.tick_params(labelsize=7,length=0,pad=3)
ax.set_xlabel('CBAM minus plain fusion (percentage points)',fontsize=8,labelpad=2)
ax.set_ylim(-.48,2.48)
ax.grid(axis='x',lw=.4,color='#cad1db')
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.48,.96),frameon=False,fontsize=7.5,handlelength=1.2,borderpad=0)
fig.savefig(p/'seed_differences.png',dpi=450)
