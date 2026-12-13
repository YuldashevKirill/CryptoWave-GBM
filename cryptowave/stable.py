from .market import *
def fx_observations(ts,bid,ask,stale,grid,max_age=3000):
    mid=(bid+ask)/2
    valid=np.isfinite(bid)&np.isfinite(ask)&(bid>0)&(ask>=bid)&(np.abs(mid-1)<=.005)&np.isfinite(stale)&(stale>=0)
    rate=asof(ts,np.where(valid,mid,np.nan),grid)
    age=grid-asof(ts,ts.astype(float)-stale,grid)
    rate[~np.isfinite(age)|(age<0)]=np.nan
    if max_age is not None:rate[age>max_age]=np.nan
    return rate,age

def mask_quote(q,age,maximum=1000):
    result=q.copy()
    if maximum is not None:result[(~np.isfinite(age))|(age<0)|(age>maximum)]=np.nan
    return result

def market_signals(q,own,rate,scale=1):
    mid=(q[:,0]+q[:,1])/2;target=(own[:,0]+own[:,1])/2
    oi=imb(q[:,2],q[:,3]);ownoi=imb(own[:,2],own[:,3])
    e=ofi_terms(q)[0];oe=ofi_terms(own)[0]
    depth=q[:,2]+q[:,3];own_depth=own[:,2]+own[:,3]
    result={}
    for n in [1,2,3,5,20]:result[f'return_{n*100}ms']=1e4*ret(mid,n)
    for k in range(1,5):result[f'return_lag{k}_100ms']=lag(result['return_100ms'],k)
    gap=1e4*np.log(div(mid*rate*scale,target))
    result['gap']=gap
    for n in [1,5]:result[f'gap_change_{n*100}ms']=gap-lag(gap,n)
    for seconds in [5,30,60]:
        result[f'gap_dev_{seconds}s']=gap-rolling_sum(lag(gap,1),seconds*10)/(seconds*10)
    result['OI']=oi
    for n in [1,5,20]:result[f'OFI_{n*100}ms']=div(rolling_sum(e,n),depth)
    result['OI_difference']=oi-ownoi
    result['OFI_difference_500ms']=result['OFI_500ms']-div(rolling_sum(oe,5),own_depth)
    return result

class StableBuilder(Builder):
    def markets(self,inst):
        if inst.startswith('1000PEPE'):
            candidates=[('PEPEUSDT_SPOT','USDT',1000),('1000PEPEUSDC_PERP','USDC',1)]
        else:
            base=inst.split('USDT')[0]
            candidates=[(base+q+'_SPOT',q,1) for q in ['USDT','USDC','FDUSD','USD1']]
        return [(m,q,s) for m,q,s in candidates if m in self.instruments]
    def quote_records(self,inst,date,grid,stop):
        times=[];values=[]
        for d in [(pd.Timestamp(date)-pd.Timedelta(days=1)).strftime('%Y-%m-%d'),date]:
            for kind in ['book','bbo']:
                table=self.read(kind,inst,d,QCOL)
                if table is None:continue
                ts=table['ts'].to_numpy();keep=ts<=stop
                times.append(ts[keep]);values.append(np.column_stack([table[c].to_numpy()[keep] for c in QCOL[1:]]))
        if not times:return np.full((len(grid),4),np.nan),np.full(len(grid),np.nan)
        ts,q=dedup(np.concatenate(times),np.concatenate(values))
        valid=np.isfinite(q).all(1)&(q[:,0]>0)&(q[:,1]>=q[:,0])&(q[:,2]>=0)&(q[:,3]>=0)
        q[~valid]=np.nan
        return asof(ts,q,grid),grid-asof(ts,ts.astype(float),grid)
    def fx_records(self,date,grid,stop,max_age=3000):
        parts=[]
        for d in [(pd.Timestamp(date)-pd.Timedelta(days=1)).strftime('%Y-%m-%d'),date]:
            p=self.meta/'stable'/(d+'.parquet')
            if p.exists():parts.append(pq.read_table(p,columns=['ts','pair','bid_px','ask_px','stale_ms']).to_pandas())
        result={'USDT':(np.ones(len(grid)),np.zeros(len(grid)))}
        table=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=['ts','pair','bid_px','ask_px','stale_ms'])
        table=table[table.ts<=stop].sort_values('ts')
        for quote in ['USDC','FDUSD','USD1']:
            f=table[table.pair==quote+'USDT']
            result[quote]=fx_observations(f.ts.to_numpy(dtype=np.int64),f.bid_px.to_numpy(float),f.ask_px.to_numpy(float),f.stale_ms.to_numpy(float),grid,max_age)
        return result
    def build(self,date,stop=None,diagnostics=False,targets=None,market_filter=None):
        start=int(pd.Timestamp(date,tz='UTC').timestamp()*1000)
        stop=min(stop,start+86400000-1) if stop is not None else start+86400000-1
        grid=np.arange(start-60100,stop+1,100,dtype=np.int64)
        take=(grid>=start)&(grid%500==0)
        fx=self.fx_records(date,grid,stop)
        frames={};availability=[];diagnostic=[]
        leaders=dict(zip(TARGETS,['BTCUSD1_SPOT','ETHUSD1_SPOT','SOLUSDC_SPOT','1000PEPEUSDC_PERP']))
        for inst in (TARGETS if targets is None else targets):
            ownraw,ownage=self.quote_records(inst,date,grid,stop);own=mask_quote(ownraw,ownage)
            frame={'ts':grid[take]}
            for market,quote,scale in self.markets(inst):
                if market_filter is not None and market not in market_filter.get(inst,[]):continue
                raw,age=self.quote_records(market,date,grid,stop);q=mask_quote(raw,age)
                rate,fxage=fx[quote]
                # Depeg and unknown/stale FX also gate alternative-market predictors.
                q[~np.isfinite(rate)]=np.nan
                fs=market_signals(q,own,rate,scale)
                fs['quote_available']=np.isfinite(mask_quote(raw,age)).all(1).astype(float)
                fs['fx_available']=np.isfinite(rate).astype(float)
                fs['available']=np.isfinite(q).all(1).astype(float)
                for name,v in fs.items():
                    assert not np.isinf(v).any(),(date,market,name)
                    frame[market+'__'+name]=v[take].astype('float32')
                availability.append(dict(date=date,instrument=inst,market=market,quote=quote,contract_scale=scale,
                    n=int(take.sum()),available=int(fs['available'][take].sum()),
                    quote_age_gt_1000=int((age[take]>1000).sum()),fx_age_gt_3000=int((fxage[take]>3000).sum())))
            frames[inst]=pd.DataFrame(frame)
        return frames,pd.DataFrame(availability),pd.DataFrame(diagnostic)
