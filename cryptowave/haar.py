import numpy as np
SQRT2=np.sqrt(2.)
def lag(x,n):
    out=np.full_like(np.asarray(x,dtype=float),np.nan)
    if n<len(x):out[n:]=x[:-n]
    return out

def rolling_sum(x,n):
    x=np.asarray(x,float);length=len(x)
    if not length:return x.copy()
    blocks=(length+n-1)//n;valid=np.isfinite(x)
    values=np.zeros(blocks*n);counts=np.zeros(blocks*n)
    values[:length]=np.where(valid,x,0.);counts[:length]=valid
    def calculate(a):
        a=a.reshape(blocks,n)
        prefix=np.cumsum(a,axis=1)
        suffix=np.cumsum(a[:,::-1],axis=1)[:,::-1]
        prefix[1:,:-1]+=suffix[:-1,1:]
        return prefix.ravel()[:length]
    out=calculate(values);count=calculate(counts)
    out[count!=n]=np.nan;out[:n-1]=np.nan
    return out

def haar(x,levels=7):
    a=np.asarray(x,float);details=[];means=[]
    for j in range(1,levels+1):
        old=lag(a,2**(j-1))
        d=(a-old)/SQRT2;a=(a+old)/SQRT2
        details.append(d);means.append(a/np.sqrt(2**j))
    return np.column_stack(details),np.column_stack(means)
