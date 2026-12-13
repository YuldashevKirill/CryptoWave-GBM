from .market import *
from .constants import *
from .haar import rolling_sum,lag
def mean_available(a):
    a=np.column_stack(a);count=np.isfinite(a).sum(1)
    return np.divide(np.nansum(a,axis=1),count,out=np.full(len(a),np.nan),where=count>0).astype('float32')

class SignalBuilder(Builder):
    def build(self,date,stop=None,start=None):
        start=int(pd.Timestamp(date,tz='UTC').timestamp()*1000) if start is None else int(start)
        end=int(pd.Timestamp(date,tz='UTC').timestamp()*1000)+86400000-1
        stop=end if stop is None else min(int(stop),end)
        grid=np.arange(start-WARMUP_MS,stop+1,100,dtype=np.int64)
        data={}
        previous=str((pd.Timestamp(date)-pd.Timedelta(days=1)).date())
        for inst in TARGETS:
            q,change_age=self.quote_history(inst,date,grid,stop)
            oi=imb(q[:,2],q[:,3]);e=ofi_terms(q)[0];depth=q[:,2]+q[:,3]
            times=[]
            for day in [previous,date]:
                for kind in ['book','bbo']:
                    tab=self.read(kind,inst,day,['ts'])
                    if tab is not None:
                        ts=tab['ts'].to_numpy();times.append(ts[ts<=stop])
            ts=np.unique(np.concatenate(times)) if times else np.array([],dtype=np.int64)
            record_age=grid-asof(ts,ts.astype(float),grid)
            data[inst]=dict(oi=oi,returns=1e4*ret((q[:,0]+q[:,1])/2,1),
                own_OFI=div(e,depth),ofi500=div(rolling_sum(e,5),depth).astype('float32'),
                oi_change=(oi-lag(oi,1)).astype('float32'),record_age=record_age,change_age=change_age)
        out={}
        for inst in TARGETS:
            peers=[i for i in TARGETS[:3] if i!=inst];m=data[inst]
            peer=mean_available([data[i]['oi'].astype('float32') for i in peers])
            delta=mean_available([data[i]['oi_change'] for i in peers])
            out[inst]=dict(ts=grid,signals=dict(returns=m['returns'],own_OI=m['oi'],own_OFI=m['own_OFI'],peer_OI=peer),
                own_oi=m['oi'],ofi500=m['ofi500'],peer_change=delta,
                peer_count=np.isfinite(np.column_stack([data[i]['oi'] for i in peers])).sum(1),
                record_age=m['record_age'],change_age=m['change_age'])
        return out
