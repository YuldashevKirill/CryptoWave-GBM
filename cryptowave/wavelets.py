from .constants import *
from .haar import haar,rolling_sum,lag
def transform(signals,own_oi,ofi500,peer_change):
    out={};energy={}
    for s in SIGNALS:
        d,a=haar(signals[s])
        for j in range(7):out[f'W1_{s}_D{j+1}']=d[:,j]
        for n in [128,512]:
            e=np.column_stack([rolling_sum(d[:,j]**2,n) for j in range(7)])
            total=e.sum(1);fast=e[:,:3].sum(1);slow=e[:,4:].sum(1)
            out[f'W2_{s}_fast_{n}']=fast/(total+ENERGY_EPS)
            out[f'W2_{s}_slow_{n}']=slow/(total+ENERGY_EPS)
            p=np.divide(e,total[:,None],out=np.full_like(e,np.nan),where=(total>0)[:,None])
            terms=np.zeros_like(p);positive=p>0
            terms[positive]=p[positive]*np.log(p[positive])
            entropy=-terms.sum(1)/np.log(7.)
            entropy[~np.isfinite(total)|(total<=0)]=np.nan
            out[f'W2_{s}_entropy_{n}']=entropy
            if n==128:energy[s]=(fast,slow)
        direction=a if s in ['returns','own_OFI'] else a-lag(a,10)
        out[f'W3_{s}_alignment']=np.sign(direction).mean(1)
        for kind,e in zip(['fast','slow'],energy[s]):
            out[f'W3_{s}_{kind}_shock']=np.log(e+ENERGY_EPS)-np.log(lag(e,10)+ENERGY_EPS)
    products=[
        own_oi*out['W2_own_OI_fast_128'],
        own_oi*out['W2_own_OI_entropy_128'],
        ofi500*out['W2_own_OFI_entropy_128'],
        ofi500*out['W3_own_OFI_fast_shock'],
        peer_change*out['W2_peer_OI_slow_128'],
        peer_change*out['W3_peer_OI_alignment'],
        own_oi*out['W3_returns_alignment'],
        ofi500*(out['W2_own_OFI_fast_128']-out['W2_returns_fast_128'])]
    out.update({f'W4_{j:02d}':x for j,x in enumerate(products,1)})
    out[PARENT]=peer_change
    result=np.column_stack([out[f] for f in FEATURES])
    if np.isinf(result).any():raise ArithmeticError('Infinite E6 feature')
    return result
