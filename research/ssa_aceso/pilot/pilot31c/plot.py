import pandas as pd,numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
d=pd.read_csv('results.tsv',sep='\t').set_index(['block','method','section','metric'])
fig,axes=plt.subplots(2,3,figsize=(13,6.7))
fig.subplots_adjust(left=.07,right=.98,top=.79,bottom=.14,hspace=.47,wspace=.27)
colors=['#006D77','#BC5223']
fig.text(.035,.925,'P31-C   |   Human ACESO variant effects',fontsize=20,weight='bold',color='#172C40')
fig.text(.035,.87,'128 GTEx left-ventricle SNVs    /    524 kb    /    Both comparisons use Original ACESO as reference',fontsize=11)
fig.legend([Line2D([],[],marker=mk,color=c,lw=0,ms=8) for mk,c in zip(['o','D'],colors)],['SSA 12.5%','Archived'],loc='upper right',bbox_to_anchor=(.98,.966),ncol=2,frameon=False)
for row,block in enumerate(['fetal','adult']):
    for col,(title,keys,labels) in enumerate([
        ('Sign agreement',[(f'Q{i}','sign') for i in range(1,5)],['Q1','Q2','Q3','Q4']),
        ('Centered effects',[('centered',k) for k in ['pearson','spearman','relL2','rms_ratio']],['Pearson','Spearman','Rel. L2','RMS ratio']),
        ('State ranking',[('ranking',k) for k in ['top1','top3','top5','rank_rho']],['Top 1','Top 3','Top 5','Mean ρ'])]):
        ax=axes[row,col]
        ax.set_title(block.capitalize()+'   /   '+title,loc='left',fontsize=12,weight='bold',color='#172C40',pad=10)
        for j,method in enumerate(['SSA','Archive']):
            x=np.arange(4)+(j-.5)*.19
            y,lo,hi=np.array([d.loc[(block,method,k,m)].values for k,m in keys]).T
            ax.errorbar(x,y,yerr=[y-lo,hi-y],fmt=['o','D'][j],color=colors[j],capsize=3,lw=1.5,ms=5)
        ax.set_xticks(range(4),labels,fontsize=9)
        ax.set_xlim(-.5,3.5);ax.set_ylim((.45,1.04) if col==0 else (0,1.24) if col==1 else (0,1.05))
        ax.set_axisbelow(True);ax.grid(axis='y',color='#DEE6EA');ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,labelcolor='#33485A')
fig.text(.035,.04,'Bars show paired 95% intervals from 2,000 variant resamples. Q1 to Q4 increase in absolute Original effect. Centering and ranking exclude controls.',fontsize=10)
fig.savefig('p31c.pdf')
fig.savefig('p31c.png',dpi=160)
