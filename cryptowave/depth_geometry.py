import numpy as np
def validate_edges(edges,n):
    edges=np.asarray(edges,float)
    if len(edges)!=n+1 or edges[0]!=0 or not np.isfinite(edges).all() or not (np.diff(edges)>0).all():
        raise ValueError('Expected zero origin and one strictly increasing upper edge per bucket')
    return edges

def near_imbalance(bid,ask,edges,threshold,mode='exact'):
    bid=np.asarray(bid,float);ask=np.asarray(ask,float)
    if bid.shape!=ask.shape or bid.ndim!=2:raise ValueError('Mismatched bucket arrays')
    edges=validate_edges(edges,bid.shape[1]);upper=edges[1:]
    match=np.flatnonzero(np.isclose(upper,threshold,rtol=0,atol=1e-10))
    if mode=='exact':
        if not len(match):return np.full(len(bid),np.nan),np.nan
        index=int(match[0])
    elif mode=='lower_full_bucket':
        hit=np.flatnonzero(upper<=threshold+1e-10)
        if not len(hit):return np.full(len(bid),np.nan),np.nan
        index=int(hit[-1])
    else:raise ValueError(mode)
    b=bid[:,:index+1];a=ask[:,:index+1]
    valid=np.isfinite(b).all(1)&np.isfinite(a).all(1)&(b>=0).all(1)&(a>=0).all(1)
    bs=b.sum(1);as_=a.sum(1);total=bs+as_
    result=np.full(len(bid),np.nan)
    np.divide(bs-as_,total,out=result,where=valid&(total>0))
    return result,float(upper[index])

def distance_to_volume(depth,edges,volume,method='step'):
    depth=np.asarray(depth,float)
    if depth.ndim!=2:raise ValueError('Expected rows by buckets')
    edges=validate_edges(edges,depth.shape[1])
    if not np.isfinite(volume) or volume<=0:raise ValueError('Training reference volume must be finite and positive')
    valid=np.isfinite(depth).all(1)&(depth>=0).all(1)
    cumulative=np.cumsum(depth,axis=1)
    reached=valid&(cumulative[:,-1]>=volume)
    censored=np.where(valid,(~reached).astype(float),np.nan)
    result=np.full(len(depth),np.nan)
    rows=np.flatnonzero(reached)
    if len(rows):
        index=np.argmax(cumulative[rows]>=volume,axis=1)
        if method=='step':result[rows]=edges[index+1]
        elif method=='linear':
            before=np.where(index>0,cumulative[rows,np.maximum(index-1,0)],0.)
            fraction=(volume-before)/depth[rows,index]
            result[rows]=edges[index]+fraction*(edges[index+1]-edges[index])
        else:raise ValueError(method)
    elif method not in ['step','linear']:raise ValueError(method)
    return result,censored

def ibp_features(bid,ask,edges,volume,method='step'):
    db,cb=distance_to_volume(bid,edges,volume,method)
    da,ca=distance_to_volume(ask,edges,volume,method)
    ratio=np.full(len(db),np.nan)
    np.divide(da,db,out=ratio,where=np.isfinite(da)&np.isfinite(db)&(db>0))
    return dict(bid_distance=db,ask_distance=da,IBP=da-db,distance_ratio=ratio,
                bid_censored=cb,ask_censored=ca)
