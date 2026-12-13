from .market import *
def signals(q,amount):
    mid=(q[:,0]+q[:,1])/2
    depth=q[:,2]+q[:,3]
    oi=imb(q[:,2],q[:,3])
    e=ofi_terms(q)[0]
    buy,sell=amount
    out={}
    for n in [1,2,3,5,10,20]:out[f'return_{n*100}ms']=1e4*ret(mid,n)
    for k in range(1,5):out[f'return_lag{k}_100ms']=lag(out['return_100ms'],k)
    for n in [1,5,20]:
        out[f'OFI_{n*100}ms']=div(rolling_sum(e,n),depth)
        out[f'TI_{n*100}ms']=div(rolling_sum(buy-sell,n),rolling_sum(buy+sell,n),True)
    for k in range(1,5):
        out[f'OFI_lag{k}_100ms']=div(lag(e,k),depth)
        out[f'TI_lag{k}_100ms']=lag(out['TI_100ms'],k)
    out['OI']=oi
    for n in [1,5]:out[f'OI_change_{n*100}ms']=oi-lag(oi,n)
    return out

class PeerBuilder(Builder):
    def build(self,date,stop=None):
        start=int(pd.Timestamp(date,tz='UTC').timestamp()*1000)
        stop=min(start+86400000-1,stop) if stop is not None else start+86400000-1
        grid=np.arange(start-2100,stop+1,100,dtype=np.int64)
        take=(grid>=start)&(grid%500==0)
        markets={}
        for inst in TARGETS[:3]:
            q,_=self.quote_history(inst,date,grid,stop)
            amount,_,_,_=self.trade_inputs(inst,date,grid,stop)
            markets[inst]={k:v[take].astype('float32') for k,v in signals(q,amount).items()}
        out={}
        for inst in TARGETS:
            frame={'ts':grid[take]}
            peers=[p for p in TARGETS[:3] if p!=inst]
            for peer in peers:
                frame.update({peer+'__'+k:v for k,v in markets[peer].items()})
            # Explicit equal-weight controls with exactly the same windows.
            for k in next(iter(markets.values())):
                a=np.column_stack([markets[p][k] for p in peers])
                count=np.isfinite(a).sum(1)
                frame['aggregate__'+k]=np.divide(np.nansum(a,axis=1),count,
                    out=np.full(len(a),np.nan),where=count>0).astype('float32')
            out[inst]=pd.DataFrame(frame)
        return out
