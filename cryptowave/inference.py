
"""Standalone daily inference using only supplied market data and frozen artifacts."""
from pathlib import Path
import json,gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb
from .constants import TARGETS,HORIZONS,FEATURES
from .market import Builder,ret,rolling_sum,imb
from .multiscale import MultiscaleBuilder,FIDS
from .peer import PeerBuilder
from .stable import StableBuilder
from .signals import SignalBuilder
from .wavelets import transform as wave_transform
from .depth import DepthSnapshot
from .interactions import PARENTS,raw_products,dense_raw

MODEL_ROOT=Path(__file__).resolve().parents[1]/'models'
def last_book_time(root,date,start):
    last=None
    for inst in TARGETS:
        path=root/'book'/inst/(date+'.parquet')
        if path.exists():
            ts=pq.read_table(path,columns=['ts'])['ts'].to_numpy()
            ts=ts[(ts>=start)&(ts<start+86400000)]
            if len(ts):last=max(last if last is not None else start,int(ts.max()))
    return last

def parents(builder,inst,date,stop):
    # Reproduce original features40 F19/F33 and book-derived F06/F39/F40.
    start=int(pd.Timestamp(date,tz='UTC').timestamp()*1000)
    grid=np.arange(start-30100,stop+1,100,dtype=np.int64)
    q,_=builder.quote_history(inst,date,grid,stop)
    mid=(q[:,0]+q[:,1])/2
    from .market import div
    rv5=np.sqrt(np.maximum(rolling_sum(ret(mid,1)**2,50),0))
    spread=1e4*div(q[:,1]-q[:,0],mid)
    take=(grid>=start)&(grid%500==0)
    result={'RV5':rv5[take].astype('float32').astype(float),
            'spread':spread[take].astype('float32').astype(float)}
    longgrid=np.arange(start-60100,stop+1,100,dtype=np.int64)
    longq,_=builder.quote_history(inst,date,longgrid,stop)
    returns=ret((longq[:,0]+longq[:,1])/2,1)
    take2=(longgrid>=start)&(longgrid%500==0)
    for name,n in [('RV30',300),('RV60',600)]:
        result[name]=np.sqrt(np.maximum(rolling_sum(returns*returns,n),0))[take2].astype('float32').astype(float)
    times=grid[take]
    book,_=builder.book(inst,date,times,stop,depth=True)
    b=book[:,4:15];a=book[:,15:26]
    nearb=b[:,:4].sum(1);neara=a[:,:4].sum(1)
    result['log_near_depth']=np.log1p(nearb+neara).astype('float32').astype(float)
    result['F06']=imb(nearb,neara).astype('float32').astype(float)
    result['F40']=(np.log((nearb+1e-8)/(b[:,6:].sum(1)+1e-8))-
                   np.log((neara+1e-8)/(a[:,6:].sum(1)+1e-8))).astype('float32').astype(float)
    for w in [5,30,60]:result['LogRV'+str(w)]=np.log(result['RV'+str(w)]+1e-12)
    return result

def predict_day(data_dir,date,threads=4,batch_size=4096,progress=print):
    root=Path(data_dir).resolve()
    start=int(pd.Timestamp(date,tz='UTC').timestamp()*1000)
    grid=start+np.arange(172800,dtype=np.int64)*500
    out={i:np.zeros((172800,3),dtype='float32') for i in TARGETS}
    stop=last_book_time(root,date,start)
    if stop is None:return grid,out
    progress('Building causal multi-scale and peer features',flush=True)
    base=MultiscaleBuilder(root).build(date,stop=stop)
    peers=PeerBuilder(root).build(date,stop=stop)
    signals=SignalBuilder(root).build(date,stop=stop)
    stable=StableBuilder(root);builder=Builder(root)
    for inst in TARGETS:
        progress('Predicting '+inst,flush=True)
        b=base.pop(inst);peer=peers.pop(inst);sig=signals.pop(inst)
        folder=MODEL_ROOT/inst;meta=json.loads((folder/'metadata.json').read_text())
        market=stable.build(date,stop=stop,targets=[inst],diagnostics=False)[0][inst]
        np.testing.assert_array_equal(b.ts,market.ts);np.testing.assert_array_equal(b.ts,peer.ts)
        n=len(b);columns=meta['raw_columns']
        F=np.column_stack([b[c].to_numpy(float) if c in b else
            market[c].to_numpy(float) if c in market else peer[c].to_numpy(float) for c in columns])
        del peer,market
        waves=wave_transform(sig['signals'],sig['own_oi'],sig['ofi500'],sig['peer_change'])
        take=(sig['ts']>=start)&(sig['ts']%500==0)
        np.testing.assert_array_equal(sig['ts'][take],b.ts)
        wave=waves[take].astype('float32').astype(float)
        del waves,sig
        with np.load(folder/'wavelet_clip.npz') as z:wave=np.clip(wave,z['lower'],z['upper'])
        old=parents(builder,inst,date,stop)
        values={p:old[p] for p in PARENTS}
        values['OI']=b.oi.to_numpy(float)
        for p in ['OFI_0p5s','TI_0p5s','Basis_dev_30s','Peer_0p5s']:values[p]=b[p].to_numpy(float)
        snap=DepthSnapshot(builder,inst,date,stop=stop)
        used4=sorted({f for head in meta['heads'].values() for f in head['e4_features']})
        e4={}
        for f in used4:
            x=old[f] if f in ['F06','F40'] else snap.column(f,meta['reference'])
            e4[f]=np.where(np.isfinite(x),x,meta['e4_means'][f])
        del snap,old
        with np.load(folder/'base_maps.npz') as z:Tbase=z['Tbase'];E5map=z['E5map']
        maps={};models={}
        for h in HORIZONS:
            with np.load(folder/(h+'_map.npz')) as z:maps[h]={k:z[k] for k in z.files}
            models[h]=lgb.Booster(model_str=(folder/(h+'.txt')).read_text(encoding='utf8'))
        present=b.book_present.to_numpy(bool)
        for begin in range(0,n,batch_size):
            end=min(n,begin+batch_size);sl=slice(begin,end)
            powers=np.polynomial.polynomial.polyvander(values['OI'][sl],7)
            rawbase=np.column_stack([powers,dense_raw(F[sl])])
            Z=rawbase@Tbase
            pv={k:v[sl] for k,v in values.items()}
            raw5=np.column_stack([dense_raw(np.column_stack([pv[p] for p in PARENTS])),raw_products(pv)])
            e5=raw5@E5map
            A=dense_raw(wave[sl])
            for hi,h in enumerate(HORIZONS):
                m=maps[h]
                head=meta['heads'][h]
                front=np.column_stack([Z,*[e4[f][sl] for f in head['e4_features']],e5])
                assert front.shape[1]==int(m['e3_start'])
                raw=np.zeros((end-begin,m['T'].shape[0]),dtype=float)
                raw[:,:front.shape[1]]=front;raw[:,int(m['wavelet_start']):]=A
                X=((raw@m['T']-m['mean'])/m['scale']).astype('float32')
                X[~present[sl]]=0
                if not np.isfinite(X).all():raise ValueError('Non-finite model inputs')
                pred=models[h].predict(X,num_threads=threads)/10000.
                pred[~present[sl]]=0
                if not np.isfinite(pred).all():raise ValueError('Non-finite predictions')
                out[inst][begin:end,hi]=pred.astype('float32')
        del b,F,wave,values,e4,maps,models,Tbase,E5map
        gc.collect()
    return grid,out

