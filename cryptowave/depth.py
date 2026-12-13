from .market import *
from .depth_geometry import near_imbalance
class DepthSnapshot:
    def __init__(self,builder,inst,date,stop=None):
        start=int(pd.Timestamp(date,tz='UTC').timestamp()*1000)
        stop=start+86400000-1 if stop is None else min(stop,start+86400000-1)
        self.grid=np.arange(start-2000,stop+1,500,dtype=np.int64)
        self.raw,_=builder.book(inst,date,self.grid,stop,depth=True)
        self.fixed={};self.volumes={};self.blocks=[]
        previous=str((pd.Timestamp(date)-pd.Timedelta(days=1)).date())
        for sl,day in [(slice(0,4),previous),(slice(4,len(self.grid)),date)]:
            edges=builder.edges.get((inst,day))
            if edges is None:continue
            b=self.raw[sl,4:15];a=self.raw[sl,15:26]
            self.blocks.append((sl,edges,b,a,np.cumsum(b,axis=1),np.cumsum(a,axis=1),
                                np.isfinite(b).all(1)&(b>=0).all(1),np.isfinite(a).all(1)&(a>=0).all(1)))

    def _volume(self,volume):
        volume=float(volume)
        if volume in self.volumes:return self.volumes[volume]
        if not np.isfinite(volume) or volume<=0:raise ValueError('Invalid frozen training volume')
        result={k:np.full(len(self.grid),np.nan) for k in ['bid_step','bid_linear','ask_step','ask_linear','bid_censored','ask_censored']}
        for sl,edges,b,a,bc,ac,bv,av in self.blocks:
            for side,depth,cumulative,valid in [('bid',b,bc,bv),('ask',a,ac,av)]:
                reached=valid&(cumulative[:,-1]>=volume);rows=np.flatnonzero(reached)
                result[side+'_censored'][sl]=np.where(valid,(~reached).astype(float),np.nan)
                if not len(rows):continue
                idx=np.argmax(cumulative[rows]>=volume,axis=1)
                step=np.full(len(depth),np.nan);linear=step.copy()
                step[rows]=edges[idx+1]
                before=np.where(idx>0,cumulative[rows,np.maximum(idx-1,0)],0.)
                linear[rows]=edges[idx]+(volume-before)/depth[rows,idx]*(edges[idx+1]-edges[idx])
                result[side+'_step'][sl]=step;result[side+'_linear'][sl]=linear
        for method in ['step','linear']:
            db=result['bid_'+method];da=result['ask_'+method]
            ratio=np.full(len(db),np.nan);np.divide(da,db,out=ratio,where=np.isfinite(da)&np.isfinite(db)&(db>0))
            result[method+'_ratio']=ratio;result[method+'_IBP']=da-db
        self.volumes[volume]=result;return result

    def column(self,name,reference):
        if name.startswith('V'):
            head,field=name.split('__');fraction,method=head[1:].rsplit('_',1)
            values=self._volume(reference*float(fraction.replace('p','.')))
            if field=='bid_distance':out=values['bid_'+method]
            elif field=='ask_distance':out=values['ask_'+method]
            elif field=='distance_ratio':out=values[method+'_ratio']
            elif field in ['bid_censored','ask_censored']:out=values[field]
            elif field=='IBP':out=values[method+'_IBP']
            elif field.startswith('IBP_change_'):
                k=1 if field.endswith('500ms') else 4
                out=values[method+'_IBP']-lag(values[method+'_IBP'],k)
            else:raise KeyError(field)
        else:
            if name not in self.fixed:
                if name=='best_OI':
                    q=self.raw[:,:4];out=imb(q[:,2],q[:,3])
                    valid=np.isfinite(q).all(1)&(q[:,0]>0)&(q[:,1]>=q[:,0])&(q[:,2]>=0)&(q[:,3]>=0)
                    out[~valid]=np.nan
                elif name.startswith('near_'):
                    mode='exact' if name.startswith('near_exact_') else 'lower_full_bucket'
                    threshold=float(name.rsplit('_',1)[1].removesuffix('bps').replace('p','.'))
                    out=np.full(len(self.grid),np.nan)
                    for sl,edges,b,a,*_ in self.blocks:out[sl]=near_imbalance(b,a,edges,threshold,mode)[0]
                else:raise KeyError(name)
                self.fixed[name]=out
            out=self.fixed[name]
        return out[4:]
