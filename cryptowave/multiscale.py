import warnings
from .market import *
WINDOWS=[.5,2.,8.,30.,60.]
SERIES=['OFI','TI','OI_mean','OI_change','NearBook','NearFar','Basis_change','Basis_dev','Peer']
FAST=['OFI','TI','OI_mean','NearBook','Basis_dev','Peer']
VERSION='multiscale-v1'
def label(w): return str(w).replace('.0','').replace('.','p')+'s'
def fid(f,w): return f+'_'+label(w)
FIDS=[fid(f,w) for f in SERIES for w in WINDOWS if not (w==.5 and f in ['OI_mean','Basis_dev'])]+[f+'_fastslow' for f in FAST]
BASE=FIDS[:-6]
GROUP={'OFI':'OFI','TI':'Trades','OI_mean':'OI Persistence','OI_change':'OI Persistence',
       'NearBook':'Book','NearFar':'Book','Basis_change':'Basis','Basis_dev':'Basis','Peer':'Peer Momentum'}
def registry():
    formulas={'OFI':'sum(canonical OFI100ms, (t-W,t]) / current best-level depth',
    'TI':'sum(buy notional - sell notional) / sum(buy notional + sell notional)',
    'OI_mean':'mean(book OI, (t-W,t])','OI_change':'OI(t)-OI(t-W)',
    'NearBook':'mean(imbalance(bucket1:4), (t-W,t])',
    'NearFar':'mean(imbalance(bucket1:4)-imbalance(bucket7:11), (t-W,t])',
    'Basis_change':'log(perp/(spot*contract_scale))(t) - value(t-W)',
    'Basis_dev':'basis(t)-mean(basis, [t-W,t))',
    'Peer':'mean(log(peer_mid(t)/peer_mid(t-W))) across other BTC/ETH/SOL'}
    source={'OFI':'book+bbo,100ms','TI':'trades,100ms; same absent-bar rules as features40',
        'OI_mean':'book,500ms','OI_change':'book+bbo sampled at500ms','NearBook':'book,500ms',
        'NearFar':'book,500ms','Basis_change':'USDT spot and perpetual book+bbo,500ms; PEPE scale1000',
        'Basis_dev':'same as Basis_change','Peer':'BTC/ETH/SOL perpetual book+bbo,500ms'}
    rows=[dict(feature_id=fid(f,w),series=f,family=GROUP[f],window_s=w,group='short' if w<=2 else 'long',
               formula=formulas[f],source=source[f]) for f in SERIES for w in WINDOWS if not(w==.5 and f in ['OI_mean','Basis_dev'])]
    rows += [dict(feature_id=f+'_fastslow',series=f,family=GROUP[f],window_s=np.nan,group='fastslow',
                  formula=fid(f,2)+' - '+fid(f,30),source=source[f]) for f in FAST]
    return pd.DataFrame(rows)
def mean_window(x,n,exclude_current=False):
    return rolling_sum(lag(x,1) if exclude_current else x,n)/n
class MultiscaleBuilder(Builder):
    def build(self,date,stop=None,diagnostics=False):
        start=int(pd.Timestamp(date,tz='UTC').timestamp()*1000)
        stop=start+86400000-1 if stop is None else min(stop,start+86400000-1)
        grid=np.arange(start-60100,stop+1,100,dtype=np.int64)
        take=np.flatnonzero(grid%500==0); bookgrid=grid[take]
        markets={}
        for inst in TARGETS:
            spot='PEPEUSDT_SPOT' if inst.startswith('1000PEPE') else inst.replace('_PERP','_SPOT')
            for name in [inst,spot]:
                q,_=self.quote_history(name,date,grid,stop)
                mid=(q[:,0]+q[:,1])/2
                market={'mid':mid[take]}
                if name==inst:
                    e,_,_,_=ofi_terms(q); total=q[:,2]+q[:,3]
                    market['oi']=imb(q[:,2],q[:,3])[take]
                    market['ofi']={w:div(rolling_sum(e,int(w*10)),total)[take] for w in WINDOWS}
                markets[name]=market
        frames={}
        for inst in TARGETS:
            spot='PEPEUSDT_SPOT' if inst.startswith('1000PEPE') else inst.replace('_PERP','_SPOT')
            m=markets[inst]
            q,present=self.book(inst,date,bookgrid,stop,True)
            for day in [str((pd.Timestamp(date)-pd.Timedelta(days=1)).date()),date]:
                edges=self.edges.get((inst,day))
                if edges is not None: assert len(edges)==12 and np.all(np.diff(edges)>0)
            db=q[:,4:15]; da=q[:,15:26]
            near=imb(db[:,:4].sum(1),da[:,:4].sum(1))
            shape=near-imb(db[:,6:].sum(1),da[:,6:].sum(1))
            bookoi=imb(q[:,2],q[:,3])
            scale=1000 if inst.startswith('1000PEPE') else 1
            basis=np.log(div(m['mid'],markets[spot]['mid']*scale))
            amount,_,_,_=self.trade_inputs(inst,date,grid,stop)
            flow=amount[0]-amount[1]; cash=amount[0]+amount[1]
            peers=[i for i in TARGETS[:3] if i!=inst]
            fs={}
            for w in WINDOWS:
                n=int(w*2)
                fs[fid('OFI',w)]=m['ofi'][w]
                fs[fid('TI',w)]=div(rolling_sum(flow,int(w*10)),rolling_sum(cash,int(w*10)),True)[take]
                if w!=.5: fs[fid('OI_mean',w)]=mean_window(bookoi,n)
                fs[fid('OI_change',w)]=m['oi']-lag(m['oi'],n)
                fs[fid('NearBook',w)]=mean_window(near,n)
                fs[fid('NearFar',w)]=mean_window(shape,n)
                fs[fid('Basis_change',w)]=basis-lag(basis,n)
                if w!=.5: fs[fid('Basis_dev',w)]=basis-mean_window(basis,n,True)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning)
                    fs[fid('Peer',w)]=np.nanmean(np.column_stack([ret(markets[i]['mid'],n) for i in peers]),axis=1)
            for f in FAST: fs[f+'_fastslow']=fs[fid(f,2)]-fs[fid(f,30)]
            total=q[:,2]+q[:,3]
            oi=np.where(total>0,(q[:,2]-q[:,3])/np.where(total>0,total,1.),0.)
            keep=bookgrid>=start
            frame={'ts':bookgrid[keep],'oi':oi[keep],'book_present':present[keep]}
            for f in FIDS:
                assert not np.isinf(fs[f]).any(),(inst,date,f)
                frame[f]=fs[f][keep].astype(np.float32)
            if diagnostics:
                frame['old_F20_definition']=(basis-mean_window(basis,60))[keep].astype(np.float32)
            frames[inst]=pd.DataFrame(frame)
        return frames
