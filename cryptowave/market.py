from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .constants import *

def lag(x,n):
    out=np.full_like(x,np.nan,dtype=float)
    out[n:]=x[:-n]
    return out

def div(a,b,zero=False):
    a,b=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float))
    good=np.isfinite(a)&np.isfinite(b)
    out=np.full(a.shape,np.nan)
    np.divide(a,b,out=out,where=good&(b>0))
    if zero: out[good&(b==0)&(a==0)]=0.
    return out

def imb(b,a,zero=False): return div(b-a,b+a,zero)

def rolling_sum(x,n):
    x=np.asarray(x,float); ok=np.isfinite(x)
    cs=np.r_[0.,np.cumsum(np.where(ok,x,0.))]
    count=np.r_[0,np.cumsum(ok)]
    out=np.full(len(x),np.nan)
    out[n-1:]=np.where((count[n:]-count[:-n])==n,cs[n:]-cs[:-n],np.nan)
    return out

def ret(mid,n):
    with np.errstate(invalid='ignore',divide='ignore'):
        return np.log(div(mid,lag(mid,n)))

def ofi_terms(q):
    old=np.vstack([np.full((1,4),np.nan),q[:-1]])
    b,a,B,A=q.T; pb,pa,pB,pA=old.T
    valid=np.isfinite(q).all(axis=1)&np.isfinite(old).all(axis=1)
    valid &= (b>0)&(a>=b)&(pb>0)&(pa>=pb)&(B>=0)&(A>=0)&(pB>=0)&(pA>=0)
    e=np.where(b>=pb,B,0)-np.where(b<=pb,pB,0)-np.where(a<=pa,A,0)+np.where(a>=pa,pA,0)
    repl=np.where(b==pb,np.maximum(B-pB,0),0)
    depl=np.where(a==pa,np.maximum(pA-A,0),0)
    changed=np.any(q!=old,axis=1).astype(float)
    for x in [e,repl,depl,changed]: x[~valid]=np.nan
    return e,repl,depl,changed

def asof(ts,values,grid):
    out=np.full((len(grid),)+values.shape[1:],np.nan)
    if len(ts):
        ix=np.searchsorted(ts,grid,side='right')-1; ok=ix>=0
        out[ok]=values[ix[ok]]
    return out

def dedup(ts,vals):
    order=np.argsort(ts,kind='stable'); ts=ts[order]; vals=vals[order]
    keep=np.r_[ts[1:]!=ts[:-1],True] if len(ts) else np.array([],bool)
    return ts[keep],vals[keep]

class Builder:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.meta=self.root
        daily=pq.read_table(self.root/'meta/daily.parquet').to_pandas()
        self.edges={(r.instrument,str(r.date)):np.r_[0.,np.array(str(r.bucket_edges_bps).split(','),float)] for r in daily.itertuples()}
        self.instruments=set(pq.read_table(self.root/'meta/instruments.parquet')['instrument'].to_pylist())
    def read(self,kind,inst,date,columns):
        if kind not in ['book','bbo','trades']:
            raise ValueError('Inference may only read market observations')
        p=self.root/kind/inst/(date+'.parquet')
        if not p.exists():return None
        return pq.read_table(p,columns=columns)

    def quote_history(self,inst,date,grid,stop):
        previous=(pd.Timestamp(date)-pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        times=[]; values=[]
        for d in [previous,date]:
            for kind in ['book','bbo']:
                tab=self.read(kind,inst,d,QCOL)
                if tab is not None:
                    t=tab['ts'].to_numpy(); keep=t<=stop
                    times.append(t[keep])
                    values.append(np.column_stack([tab[c].to_numpy()[keep] for c in QCOL[1:]]))
        if not times: return np.full((len(grid),4),np.nan),np.full(len(grid),np.nan)
        ts,q=dedup(np.concatenate(times),np.concatenate(values))
        valid=np.isfinite(q).all(axis=1)&(q[:,0]>0)&(q[:,1]>=q[:,0])&(q[:,2]>=0)&(q[:,3]>=0)
        q[~valid]=np.nan
        _,_,_,changed=ofi_terms(q)
        # An invalid record breaks knowledge of the last change; the first valid observation is not a known update.
        changes=np.maximum.accumulate(np.where(changed==1,np.arange(len(ts)),-1))
        breaks=np.maximum.accumulate(np.where(~valid,np.arange(len(ts)),-1))
        known=(changes>=0)&(changes>breaks)
        last=np.where(known,ts[np.maximum(changes,0)].astype(float),np.nan)
        return asof(ts,q,grid),grid-asof(ts,last,grid)

    def market(self,inst,date,full=False,stop=None):
        start=int(pd.Timestamp(date,tz='UTC').timestamp()*1000)
        stop=start+86400000-1 if stop is None else stop
        grid=np.arange(start-30100,stop+1,100,dtype=np.int64)
        take=np.flatnonzero(grid%500==0)
        q,age=self.quote_history(inst,date,grid,stop)
        b,a,B,A=q.T; mid=(b+a)/2; total=B+A; oi=imb(B,A)
        e,repl,depl,changed=ofi_terms(q)
        ofi5=rolling_sum(e,5)
        out=dict(ts=grid[take],mid=mid[take],oi=oi[take],r100=ret(mid,1)[take],
                 r500=ret(mid,5)[take],nofi500=div(ofi5,total)[take])
        if full:
            rv=np.sqrt(np.maximum(rolling_sum(ret(mid,1)**2,50),0))
            low=pd.Series(mid).rolling(100,min_periods=100).min().to_numpy()
            high=pd.Series(mid).rolling(100,min_periods=100).max().to_numpy()
            position=div(mid-low,high-low)
            position[np.isfinite(high)&(high==low)]=.5
            dm=mid-lag(mid,1)
            up=np.where(np.isfinite(dm),(dm>0).astype(float),np.nan)
            down=np.where(np.isfinite(dm),(dm<0).astype(float),np.nan)
            spread=1e4*div(a-b,mid)
            fs={'F01':div(ofi5,total),'F04':oi-lag(oi,5),'F08':div(rolling_sum(e,20),total),
                'F10':oi*spread/2,'F19':spread,'F22':div(rolling_sum(repl,10),total),
                'F23':div(rolling_sum(depl,10),total),'F25':div(ofi5-lag(ofi5,5),total),
                'F31':ret(mid,5),'F32':ret(mid,20),'F33':rv,'F34':div(ret(mid,10),rv+EPS_R),
                'F35':position,'F36':imb(rolling_sum(up,20),rolling_sum(down,20),True),
                'F37':rolling_sum(changed,20)/2,'F38':age}
            out.update({k:v[take] for k,v in fs.items()})
            out.update(self.trade_features(inst,date,grid,take,stop))
        return out

    def trade_inputs(self,inst,date,grid,stop):
        previous=(pd.Timestamp(date)-pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        cols=['ts']+[f'{s}_{c}' for s in ['buy','sell'] for c in ['qty','vwap','n','max_qty','last_ms']]
        times=[]; vals=[]; known=np.zeros(len(grid),bool)
        for d in [previous,date]:
            tab=self.read('trades',inst,d,cols)
            if tab is None: continue
            day=int(pd.Timestamp(d,tz='UTC').timestamp()*1000)
            known |= (grid>=day)&(grid<day+86400000)
            t=tab['ts'].to_numpy(); ok=t<=stop
            times.append(t[ok]); vals.append(np.column_stack([tab[c].to_numpy()[ok] for c in cols[1:]]))
        ts,raw=dedup(np.concatenate(times),np.concatenate(vals)) if times else (np.array([],np.int64),np.empty((0,10)))
        dense=np.zeros((len(grid),10)); dense[~known]=np.nan
        hit=(ts>=grid[0])&(ts<=grid[-1])
        idx=(ts[hit]-grid[0])//100
        assert np.all((ts[hit]-grid[0])%100==0)
        dense[idx]=raw[hit]
        amount=[]; count=[]; maximum=[]; last=[]
        for off in [0,5]:
            qty,vwap,n,mx,lastms=dense[:,off:off+5].T
            valid=np.isfinite(qty)&np.isfinite(n)&(qty>=0)&(n>=0)
            cash=np.where(valid&(qty==0)&(n==0),0.,qty*vwap)
            cash[~valid]=np.nan
            count.append(np.where(valid,n,np.nan)); amount.append(cash)
            maximum.append(np.where(valid&(n==0),0.,np.where(valid,mx,np.nan)))
            rq,rv,rn,rm,rl=raw[:,off:off+5].T
            unknown=~np.isfinite(rq)|~np.isfinite(rn)
            event=unknown|((rn>0)&np.isfinite(rl))
            et=ts[event]; ev=np.where(unknown[event],np.nan,et-rl[event])
            last.append(asof(et,ev,grid))
        return amount,count,maximum,last

    def trade_features(self,inst,date,grid,take,stop):
        amount,count,maximum,last=self.trade_inputs(inst,date,grid,stop)
        flow=amount[0]-amount[1]; total=amount[0]+amount[1]
        ti5=div(rolling_sum(flow,5),rolling_sum(total,5),True)
        maxb=pd.Series(maximum[0]).rolling(20,min_periods=20).max().to_numpy()
        maxa=pd.Series(maximum[1]).rolling(20,min_periods=20).max().to_numpy()
        fs={'F02':ti5,'F12':div(rolling_sum(flow,20),rolling_sum(total,20),True),
            'F26':imb(rolling_sum(count[0],20),rolling_sum(count[1],20),True),
            'F27':rolling_sum(count[0]+count[1],20)/2,'F28':ti5-lag(ti5,5),
            'F29':imb(maxb,maxa,True),'F30':(last[0]-last[1])/1000,
            '_tradeflow500':rolling_sum(flow,5)}
        return {k:v[take] for k,v in fs.items()}

    def book(self,inst,date,grid,stop,depth=False):
        cols=QCOL+(BID_BUCKETS+ASK_BUCKETS if depth else [])
        arr=np.full((len(grid),len(cols)-1),np.nan); present=np.zeros(len(grid),bool)
        previous=(pd.Timestamp(date)-pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        for d in [previous,date]:
            tab=self.read('book',inst,d,cols)
            if tab is None: continue
            ts=tab['ts'].to_numpy(); ok=(ts>=grid[0])&(ts<=grid[-1])&(ts<=stop)
            ix=(ts[ok]-grid[0])//500
            arr[ix]=np.column_stack([tab[c].to_numpy()[ok] for c in cols[1:]])
            present[ix]=True
        return arr,present
