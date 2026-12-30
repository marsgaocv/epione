import numpy as np,pandas as pd,os,warnings
from pathlib import Path
warnings.filterwarnings('ignore',category=RuntimeWarning)
np.seterr(all='ignore')
o=Path('../../../epione/P28')
p=Path('run-57255573')
d=Path(os.environ['SCRATCH'])/'epione_work/site/gse205117'
read=lambda f:pd.read_csv(f,sep='\t',float_precision='round_trip')
C=read(d/'rna/cells.tsv.gz').set_index(pd.read_csv(d/'rna/cells.tsv.gz',sep='\t',nrows=0).columns[0])
emb=pd.read_parquet(d/'scgpt/stage1_ft160k_mixed/embedding.parquet',columns=['obs_names'])
C=C.loc[emb.obs_names[emb.obs_names.isin(C.index)]].sort_values('sample',kind='stable')
assert len(C)==43123 and C.index.is_unique
ids=np.load(p/'cell_indices.npy')[256:]
assert np.array_equal(ids,np.load('run-56637761/cell_indices.npy')[256:])
types=C.celltype.fillna('Unknown').values[ids]
stage=C['sample'].str.split('_').str[0].values[ids]
win=read(p/'windows.tsv').iloc[256:]
assert (win.fold=='fold4').all() and (win.end-win.start==196608).all()
pk=read('pilot10/peaks.tsv')
panel=read(p/'panel.tsv')
bed=pd.read_csv('pilot10/windows.bed',sep='\t',names=['chrom','start','end','fold']).iloc[panel.wi].reset_index(drop=True)
assert (pk.chrom==bed.chrom).all() and (pk.start>=bed.start).all() and (pk.start<bed.end).all() and np.allclose(panel.logFC,pk.logFC)
u,i=np.unique(panel.wi,return_inverse=True)
assert len(u)==610 and len(pk)==1228
import sys,json
paired=sys.argv[1]=='paired'
jobs=[Path('run-'+arg) for arg in sys.argv[2:]]
prior=[Path('run-'+arg) for arg in ['57271654','57271655','57271653']]
if paired:o=o/'paired'
assert len(jobs)==3
logs=[[json.loads(t) for t in (j/'metrics.jsonl').read_text().splitlines()] for j in jobs]
from verify_outputs import check
dev_seconds={}
for arm,j,log,prev in zip(['F524','F1','S6'],jobs,logs,prior):
 dev_seconds[id(log)]=check(j,prev,arm,log,pk)
 assert all((p/f).read_bytes()==(j/f).read_bytes() for f in ['panel.tsv','windows.tsv','cell_indices.npy'])
 assert len([l for l in log if l['event']=='train'])==1000
names=['A0','B0','C0','A1','B1','C1']
pairs=[(0,3),(1,4),(2,5),(0,1),(0,2),(1,2),(3,4),(3,5),(4,5),(6,7),(8,9),(10,11)]
names+=['BA0','BA1','CA0','CA1','CB0','CB1']
def pred(name):
 if paired and name[1]=='0':return np.load(prior['ABC'.index(name[0])]/'pred-1000.npy',mmap_mode='r')
 return np.load(jobs['ABC'.index(name[0])]/('pred-'+('1000' if name[1]=='1' else '0')+'.npy'),mmap_mode='r')
rng=np.random.default_rng(20)
def draws(n):return np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),2000)])
wa=draws(64)
wd=draws(610)[:,i]
rows=[]; tests={'ATAC':[],'Dev':[]}
def ci(x):
 return np.nanpercentile(x[1:],[2.5,97.5]) if np.isfinite(x[1:]).any() else [np.nan]*2
def save(panel,group,label,n,nw,metric,arr):
 arr=list(arr)+[arr[b]-arr[a] for a,b in [(0,1),(3,4),(0,2),(3,5),(1,2),(4,5)]]
 for a,b in pairs:
  x,y=arr[a],arr[b]
  z=(y-x)*(-1 if metric in ['loss','MSE'] else 1)
  rel=100*z/abs(x);rel[~np.isfinite(rel)]=np.nan
  if a>=6:rel[:]=np.nan
  r=dict(panel=panel,group=group,label=label,n=int(n),windows=int(nw),metric=metric,base=names[a],long=names[b],baseline=x[0],extended=y[0],gain=z[0],relative_pct=rel[0],valid=int(np.isfinite(z[1:]).sum()),p_adj=np.nan)
  for k,v in [('gain',z),('relative',rel),('base',x),('long',y)]:r[k+'_lo'],r[k+'_hi']=ci(v)
  rows.append(r)
  if group!='overall' and nw>=10 and np.isfinite(z).all() and z[1:].std()>1e-14 and (metric!='direction' or np.unique(z).size>10):
   sd=z[1:].std()
   tests[panel].append((r,abs(z[0])/sd,abs(z[1:]-z[0])/sd))
def corr(n,x,y,xx,yy,xy):
 a=xx-x*x/n;b=yy-y*y/n
 return np.where((a>0)&(b>0),(xy-x*y/n)/np.sqrt(a*b),np.nan)
data=np.load(p/'standard.npz')
Y=data['target'].astype(float)
assert Y.shape==(64,6144,64)
def pool(x):return np.log1p(x.reshape(64,192,32,64).sum(2))
B=pool(Y)
strength=Y.reshape(64,192,32,64).sum((2,3))
cut=np.median(strength[strength>0])
over=np.zeros_like(strength,bool)
for j,w in enumerate(win.itertuples()):
 starts=w.start+1024*np.arange(192)
 for t in pk[pk.chrom==w.chrom].itertuples():
  over[j]|=(starts<t.end)&(starts+1024>t.start)
regions={'Zero':strength==0,'Low positive':(strength>0)&(strength<=cut),'High positive':strength>cut,'DA overlap':over,'No DA overlap':~over}
cells={('overall','All'):np.ones_like(ids,bool)}
for g,v in [('type',types),('stage',stage)]:
 for l in np.unique(v):cells[g,l]=v==l
print('cut',cut,'types',len(cells),flush=True)
def score(a,b):
 a=a-a.mean(-1,keepdims=True);b=b-b.mean(-1,keepdims=True)
 k=np.abs(b).sum(-1)>0
 return (a*b).sum(-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+1e-8),k
def calc(m,mask=None):
 if mask is not None:m=m*mask[:,None,:]
 z=(wa@m.reshape(64,-1)).reshape(len(wa),7,64)
 a= z.sum(2).T
 return dict(log_r=corr(*a[:6]),cell_r=np.nanmean(corr(*z[:,:6].transpose(1,0,2)),axis=1),MSE=a[-1]/a[0])
def avg(v,k):return (wa@np.where(k,v,0))/(wa@k.astype(float))
def moments(x,y):
 return np.stack([np.ones_like(x),x,y,x*x,y*y,x*y,(x-y)**2],axis=1).sum(2)
res={}
def put(g,l,n,w,vals):
 for key,v in vals.items():res.setdefault((g,l,n,w,key),[]).append(v)
L=np.log1p(Y)
for name in names[:6]:
 X=pred(name).astype(float)
 assert X.shape==Y.shape and np.isfinite(X).all()
 A=pool(X);H=np.log1p(X)
 mm=np.stack([moments(x[None],y[None])[0] for x,y in zip(H,L)])
 loss=[]
 for x,y in zip(X,Y):
  a=x+1e-6;b=y+1e-6;s=a.sum(0)
  loss.append((-(b*np.log(a/s)).sum(0)+.2*(s-b.sum(0)*np.log(s)))/6144)
 loss=np.array(loss)
 if not paired and name[1]=='0':np.testing.assert_allclose(loss.mean(1),data[dict(A='F524',B='F1',C='S6')[name[0]]+'_loss'],rtol=2e-5)
 for (g,l),mask in cells.items():
  val=calc(mm,mask)
  n=mask.sum(1)
  val['loss']=(wa@(loss*mask).sum(1))/(wa@n)
  put(g,l,n.sum(),(n>0).sum(),val)
  spec=np.zeros(64)
  for j in np.where(n>=2)[0]:
   v,k=score(A[j][:,mask[j]],B[j][:,mask[j]])
   if k.any():spec[j]=v[k].mean()
  if (n>=2).any():put(g,l,n[n>=2].sum(),(n>=2).sum(),{'spec':avg(spec,n>=2)})
 v,k=score(A,B)
 for l,mask in regions.items():
  m=np.stack([moments(x[t][None],y[t][None])[0] for x,y,t in zip(H,L,mask.repeat(32,1))])
  val=calc(m)
  put('region',l,mask.sum(),mask.any(1).sum(),val)
  keep=k&mask
  if keep.any():put('region',l,keep.sum(),keep.any(1).sum(),{'spec':avg((v*keep).sum(1)/keep.sum(1),keep.any(1))})
 print(name,flush=True)
for key,arr in res.items():save('ATAC',*key,arr)
fc=np.column_stack([read(j/'fc.tsv')[col].values for col,paths in [('after' if paired else 'before',prior),('after',jobs)] for j in paths])
assert fc.shape==(1228,6) and np.isfinite(fc).all()
groups={('overall','All'):np.ones(len(pk),bool)}
for t in sorted(pk.celltype.unique()):groups['type',t]=(pk.celltype==t).values
q=pd.qcut(pk.logCPM,3,labels=['Low CPM','Mid CPM','High CPM'])
for l in q.cat.categories:groups['region',l]=(q==l).values
print('CPM',pk.logCPM.quantile([1/3,2/3]).tolist())
for (g,l),k in groups.items():
 w=wd[:,k]; n=w.sum(1)[:,None]
 x=fc[k];y=panel.logFC.values[k,None]
 a,b,c,e,f=[w@h for h in [x,y,x*x,y*y,x*y]]
 for key,val in dict(fc_r=corr(n,a,b,c,e,f),direction=100*(w@(np.sign(x)==np.sign(y)))/n,slope=(f-a*b/n)/(e-b*b/n),MSE=(w@((x-y)**2))/n).items():
  save('Dev',g,l,k.sum(),len(np.unique(i[k])),key,val.T)
for panelname,tt in tests.items():
 maximum=np.max([v for _,_,v in tt],axis=0)
 print(panelname,len(tt))
 for r,z,_ in tt:r['p_adj']=(1+(maximum>=z).sum())/2001
df=pd.DataFrame(rows)
ref=read(p/'intervals.tsv')
for r in df[df.group=='overall'].itertuples():
 if r.metric=='MSE':continue
 key={'cell_r':'per_cell_r'}.get(r.metric,r.metric)
 for name,value in [(r.base,r.baseline),(r.long,r.extended)]:
  if paired or name not in names[:3]:continue
  name=dict(A='F524',B='F1',C='S6')[name[0]]
  expected=ref[(ref.method==name)&(ref.reference=='absolute')&(ref.metric==key)].estimate.item()
  np.testing.assert_allclose(value,expected,rtol=3e-6)
o.mkdir(exist_ok=True)
df[df.group=='overall'].to_csv(o/'overall.csv',index=False)
df.to_csv(o/'results.csv',index=False)
print('verified',len(df),flush=True)
print(df[df.p_adj<=.05][['panel','label','metric','base','long','gain','p_adj']].head(30).to_string(index=False))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
for pn,metrics in [('ATAC',['log_r','cell_r','spec','loss','MSE']),('Dev',['fc_r','direction','slope','MSE'])]:
 sub=df[(df.panel==pn)&(((df.base=='A1')&df.long.isin(['B1','C1']))|(df.base.isin(['A0','B0','C0'])&(df.base.str[0]==df.long.str[0])))]
 labs=sub[['group','label']].drop_duplicates().values.tolist()
 fig,axs=plt.subplots(1,len(metrics),figsize=(4*len(metrics),.31*len(labs)+2.9),squeeze=False)
 for j,(ax,metric) in enumerate(zip(axs[0],metrics)):
  a=np.full((len(labs),5),np.nan)
  star=np.zeros_like(a,bool)
  ticks=[]
  for h,(g,l) in enumerate(labs):
   part=sub[(sub.group==g)&(sub.label==l)]
   t=part[part.metric==metric]
   ticks.append(l.replace('_',' ')+f'  ({part.iloc[0].windows})')
   if len(t):
    a[h]=t.gain
    star[h]=t.p_adj<=.05
  scale={'loss':1e8,'MSE':1e8 if pn=='ATAC' else 1,'direction':1}.get(metric,1e3)
  a*=scale
  lim=max(.0001,np.nanpercentile(abs(a),92))
  ax.set_facecolor('#e1e5ea')
  ax.imshow(a,aspect='auto',cmap='RdBu',norm=Normalize(-lim,lim))
  ax.set_yticks(range(len(labs)),ticks if j==0 else ['']*len(labs),fontsize=9)
  ax.set_xticks(range(5),['ΔA','ΔB','ΔC','B−A','C−A'],fontsize=9)
  ax.tick_params(length=0,top=True,labeltop=True,bottom=False,labelbottom=False)
  ax.set_title(dict(log_r='Log r',cell_r='Cell r',spec='Specificity',loss='Loss reduction',MSE='MSE reduction',fc_r='Log2FC r',direction='Direction (pp)',slope='Slope')[metric]+({1:'',1e3:' × 10³',1e8:' × 10⁸'}[scale]),pad=12)
  for h,row in enumerate(a):
   if h and labs[h][0]!=labs[h-1][0]:ax.axhline(h-.5,color='black',lw=1)
   for k,x in enumerate(row):
    if np.isfinite(x):ax.text(k,h,format(x,'.2g')+('*' if star[h,k] else ''),fontsize=8,color='white' if abs(x)>.58*lim else '#132534',va='center',ha='center')
  for sp in ax.spines.values():sp.set_visible(False)
 fig.suptitle(('P27 vs ' if paired else '')+'P28   /   '+pn+'   •   Adaptation and tuned context gains',fontsize=16,y=.98)
 fig.text(.02,.044,'Δ = tuning gain     A = 524 Dense     B = 1M Dense     C = 1M SSA 6.25%      |      Blue = positive change or lower error     Red = negative change or higher error     Grey = unavailable     * adjusted p ≤ .05',fontsize=10)
 fig.text(.02,.014,'Numbers in parentheses count windows before metric-specific filters. Each color scale saturates at its 92nd percentile of absolute changes. See CSV for exact estimates and intervals.',fontsize=9)
 fig.tight_layout(rect=[0,.075,1,.92])
 fig.savefig(o/(pn+'.png'),dpi=155)
 plt.close(fig)

response=[]
for endpoint,w in [('ATAC',wa),('Dev',wd)]:
 for j in [0,3]:
  if j==0: previous={}
  if endpoint=='ATAC':
   a,b,c=map(pred,names[j:j+3])
   samples=((x.astype(float)-z,y.astype(float)-z) for z,x,y in zip(a,b,c))
  else:
   a,b,c=fc[:,j:j+3].T
   samples=zip(b-a,c-a)
  m=np.array([[x.size,x.sum(),y.sum(),(x*x).sum(),(y*y).sum(),(x*y).sum(),((x-y)**2).sum()] for x,y in samples])
  n,s,t,ss,tt,st,err=(w@m).T
  for key,vec in dict(r=corr(n,s,t,ss,tt,st),dense_rms=np.sqrt(ss/n),ssa_rms=np.sqrt(tt/n),ratio=np.sqrt(tt/ss),rel_L2=np.sqrt(err/ss)).items():
   response.append([endpoint,j//3,key,vec[0],*ci(vec)])
   if j:
    change=vec-previous[key]
    response.append([endpoint,'change',key,change[0],*ci(change)])
   previous[key]=vec
pd.DataFrame(response,columns=['panel','tuned','metric','estimate','lower','upper']).to_csv(o/'context.csv',index=False)
fig,ax=plt.subplots(2,2,figsize=(12,7),layout='constrained')
if paired:sys.exit(0)
times=[]
hist=[]
for arm,log in zip('ABC',logs):
 def evs(k):return [v for v in log if v['event']==k]
 cache=evs('panel')[0]
 tr=evs('trained')[0]
 assert tr['paired']==3990 and tr['changed']==80
 for inf in evs('inference'):
  ms=wa@np.array(inf['ms'])/64
  times.append([arm,inf['step'],tr['cnn_s'],cache['wall'],tr['cache_hits'],tr['train_seconds'],tr['peak'],ms[0],*ci(ms),inf['peak'],dev_seconds[id(log)]])
 train=pd.DataFrame(evs('train'))
 train['arm']=arm
 hist.append(train)
 for axis,key in zip(ax[0],['atac','stage']):
  axis.plot(train.step,train[key].rolling(50,min_periods=10).mean(),label=arm)
  axis.set_title('Training '+key+' • 50-step mean')
 for axis,key in zip(ax[1],['val_loss','val_pearson_log']):
  axis.plot([r['step'] for r in evs('eval')],[r['metrics'][key] for r in evs('eval')],'.-',label=arm)
  axis.set_title(key+' • P15 checkpoints')
for arm,j in zip('ABC',prior):
 old=[json.loads(l) for l in (j/'metrics.jsonl').read_text().splitlines()]
 hist27=pd.DataFrame([v for v in old if v['event']=='train'])
 e27=[v for v in old if v['event']=='eval']
 for axis,key in zip(ax[0],['atac','stage']):
  axis.plot(hist27.step,hist27[key].rolling(50,min_periods=10).mean(),'--',label='P27 '+arm,color='C'+str('ABC'.index(arm)),alpha=.7)
 for axis,key in zip(ax[1],['val_loss','val_pearson_log']):
  axis.plot([v['step'] for v in e27],[v['metrics'][key] for v in e27],'--',label='P27 '+arm,color='C'+str('ABC'.index(arm)),alpha=.7)
for axis in ax.flat:
 axis.legend()
 axis.grid(alpha=.2)
 axis.set_xlabel('Optimizer step')
fig.savefig(o/'curves.png',dpi=160)
pd.concat(hist).to_csv(o/'history.csv',index=False)
pd.DataFrame(times,columns='arm step cnn_uncached_total_s panel_load_s hits train_s train_GiB mean_ms low_ms high_ms infer_GiB dev_s'.split()).to_csv(o/'timing.csv',index=False)
print('complete')

