"""Plot fixed-panel ATAC and sampled objective components from saved logs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(p,a,b,c,out):
    steps=[0,100,250,500,1000]
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for name,log,key,color in [('P7',p,'ssa','#5d6776'),('P11-A',a,'eval','#147e85'),
                               ('P11-B',b,'eval','#7657bd'),('P11-C',c,'eval','#cd531b')]:
        for panel,metric,title in [(ax[0,0],'train_loss','Training'),(ax[0,1],'val_loss','Validation')]:
            y=np.array([log[key,i]['metrics'][metric] for i in steps])
            panel.plot(steps,(y-y[0])*1e9,'o-',label=name,color=color,ms=4)
            panel.set_title(title+' ATAC change from frozen (1e-9)')
            panel.set_xticks(steps)
    ax[0,0].legend(ncol=2)
    for panel,log,name in [(ax[1,0],a,'P11-A'),(ax[1,1],c,'P11-C')]:
        for field,label,color in [('atac','ATAC','#147e85'),('stage','Scaled stage','#7657bd'),('total','Total','#cd531b')]:
            y=np.array([log['train',i][field] for i in range(1,1001)])
            panel.plot(np.arange(25,1001,25),y.reshape(-1,25).mean(1)*1e6,label=label,color=color)
        panel.set_title(name+' sampled training loss (1e-6), 25-step means')
        panel.set_ylim(bottom=0)
    ax[1,0].legend(ncol=3,fontsize=9,loc='lower right')
    for panel in ax.flat:
        panel.set_xlabel('Optimizer step')
        panel.grid(alpha=.18)
        panel.spines[['top','right']].set_visible(False)
    fig.savefig(out/'loss.png',dpi=160)
