import json,pandas as pd,numpy as np
for m in('satu','dua'):
    import glob
    for f in glob.glob(f'h_{m}/*.log'):
        L=json.load(open(f,encoding='utf8')); print('\n'.join(l for l in ''.join(x['data'] for x in L if x['stream_name']=='stdout').splitlines() if ' benar ' in l)); e=''.join(x['data'] for x in L if x['stream_name']!='stdout'); print(e[e.index('Traceback'):][-1500:] if 'Traceback' in e else '')
d=pd.concat([pd.read_parquet(f'h_{m}/prob4_{m}.parquet') for m in('satu','dua')]).reset_index(drop=True)
KE=np.array([0,0,-1,1,2,3,-9]); d['t']=KE[d.y]; g=lambda k:d[[f'{k}{j}' for j in range(4)]].to_numpy()
C,D,O=g('conv'),g('dino'),g('lama'); G=(C+D)/2
dec=lambda p,h=.5:np.where(p.max(1)<h,-1,p.argmax(1))
o=np.array([0,0,-1,1])[O.argmax(1)]                       # lama: sehat, bercak(+antraknosa), keriting
r3=pd.read_parquet('../latih3/h_semua/prob3_semua.parquet').set_index(['src','nama']); r3=r3[~r3.index.duplicated()].reindex(pd.MultiIndex.from_frame(d[['src','nama']])); p3=(r3[[f'conv{j}' for j in range(6)]].to_numpy()+r3[[f'dino{j}' for j in range(6)]].to_numpy())/2
q3=np.stack([p3[:,2],p3[:,0]+p3[:,1],p3[:,3],p3[:,4],p3[:,5]],1); a3=q3.argmax(1)-1
S=['KUPANG','INDIA','PONOROGO','COLD','LANKA','WEB2019']; T=d.t.to_numpy(); s=d.src.to_numpy()
bal=lambda a,m:np.mean([(a[m&(T==k)]==k).mean() for k in np.unique(T[m])])
def tab(n,cl):
    print('\n'+n)
    for nm,a in cl.items():
        R=[bal(a,(s==x)&M) for x in S if ((s==x)&M).any()]; print(f'{nm:14s} rata {np.mean(R):.3f} ',dict(zip([x for x in S if ((s==x)&M).any()],np.round(R,2))))
three=lambda p:np.where(p[:,:2].max(1)<.5,-1,p[:,:2].argmax(1)); M=(T>=-1)&(T<=1)
tab('ADIL 3 jawaban (sehat, bercak, keriting), rata per kelas',{'lama':o,'latih3':q3[:,:3].argmax(1)-1,'conv':three(C),'dino':three(D),'gabung':three(G)})
M=T>=-1; tab('5 jawaban',{'latih3':a3,'conv':dec(C),'dino':dec(D),'gabung':dec(G)})
sick=(T>=0); W=(T>=-1)
print('\nsakit dikira sehat / sehat dikira sakit'); 
for nm,a in(('lama',o),('latih3',a3),('gabung',dec(G))): print(f'{nm:8s}',{x:(round((a[(s==x)&sick]==-1).mean(),2),round((a[(s==x)&(T==-1)]!=-1).mean(),2)) for x in S})
print('gejala yang benar menyala (>=.5):',{x:round((G[(s==x)&sick][np.arange(((s==x)&sick).sum()),T[(s==x)&sick]]>=.5).mean(),2) for x in S})
print('\nsepakat+yakin')
for h in(.6,.7,.8):
    yk=np.maximum(G.max(1),1-G.max(1)); ok=(dec(C)==dec(D))&(yk>=h); print(h,'dijawab/benar',{x:(round(ok[(s==x)&W].mean(),2),round((dec(G)==T)[(s==x)&W&ok].mean(),2)) for x in S}, 'asing',round(ok[T==-9].mean(),2))
yo=O.max(1)>=.8; print('lama .8 (3 kelas)',{x:(round(yo[(s==x)&W&(T<=1)].mean(),2),round((o==T)[(s==x)&W&(T<=1)&yo].mean(),2)) for x in S})
print('lama .8 semua gejala',{x:(round(yo[(s==x)&W].mean(),2),round((o==T)[(s==x)&W&yo].mean(),2)) for x in S})
A=d.y==0; print('antraknosa LANKA -> bercak menyala',(G[A,0]>=.5).mean(), 'COLD tungau',np.bincount(dec(G)[(d.asli=='mites_thrips')]+1,minlength=5)); print('lain ->',np.bincount(dec(G)[T==-9]+1,minlength=5))
for x in('KUPANG','PONOROGO','COLD','INDIA'): print(x); print(pd.crosstab(T[(s==x)],dec(G)[(s==x)]).to_string())
