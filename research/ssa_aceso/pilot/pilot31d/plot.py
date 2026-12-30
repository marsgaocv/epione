import pandas as pd,numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
d=pd.read_csv('summary.tsv',sep='\t').set_index(['block','method','section','q','metric'])
fig,axes=plt.subplots(2,4,figsize=(14,6.3))
fig.subplots_adjust(left=.056,right=.98,top=.78,bottom=.15,hspace=.54,wspace=.31)
colors=['#00736f','#bc5123']
fig.text(.035,.923,'P31-D   |   Cell-state ranking robustness',fontsize=19,weight='bold',color='#142b44')
fig.text(.035,.865,'128 left-ventricle SNVs   /   32 variants per quartile   /   Original ACESO defines the strongest state and all quartiles',fontsize=11)
fig.legend([Line2D([],[],marker=mk,color=c,lw=0,ms=8) for mk,c in zip(['o','D'],colors)],['SSA 12.5%','Archived'],loc='upper right',bbox_to_anchor=(.98,.97),ncol=2,frameon=False)
for row,block in enumerate(['fetal','adult']):
    for col,(section,title) in enumerate([('gap','Top 1 by absolute gap'),('relative_gap','Top 1 by relative gap'),('peak','Top 1 by peak effect'),('incorrect','Relative loss on misses')]):
        ax=axes[row,col]
        for j,method in enumerate(['SSA','Archive']):
            keys=[(0,'relative_'+s) for s in ('mean','median','p90')] if col==3 else [(q,'top1') for q in range(1,5)]
            x=np.arange(len(keys))+(j-.5)*.17
            z=np.array([d.loc[(block,method,section,q,k),['estimate','lo','hi']].values for q,k in keys])
            v,l,h=z.T
            ax.vlines(x,l,h,color=colors[j],lw=1.6)
            ax.scatter(x,v,color=colors[j],s=32,marker=['o','D'][j])
        ax.set_title(title,loc='left',fontsize=11,weight='bold',color='#142b44',pad=9)
        if col==0:ax.set_ylabel(block.capitalize(),weight='bold',fontsize=12)
        ax.set_xticks(range(len(keys)),['Mean','Median','P90'] if col==3 else ['Q1','Q2','Q3','Q4'])
        ax.set_xlim(-.45,len(keys)-.55)
        ax.set_ylim(-.025,1.04);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_axisbelow(True);ax.grid(axis='y',color='#DEE6EA');ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5,labelcolor='#33485A',labelsize=9)
fig.text(.035,.04,'Bars show paired 95% intervals from 2,000 variant resamples. Q1 is smallest. Relative gaps and losses are fractions of each variant’s peak absolute effect.',fontsize=10)
fig.savefig('ranking.pdf')
fig.savefig('ranking.png',dpi=130)
