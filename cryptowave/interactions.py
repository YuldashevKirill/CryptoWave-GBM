import numpy as np
def raw_interaction(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    vx=np.isfinite(x);vy=np.isfinite(y)
    x0=np.where(vx,x,0.);y0=np.where(vy,y,0.)
    return np.column_stack([x0*y0,x0*vy,y0*vx,vx&vy])

PARENTS=['RV5','RV30','RV60','LogRV5','LogRV30','LogRV60','spread','log_near_depth']
PAIRS=[('OI','RV5'),('OI','RV30'),('OI','RV60'),('OI','spread'),('OI','log_near_depth'),
 ('OFI_0p5s','RV30'),('OFI_0p5s','log_near_depth'),('TI_0p5s','RV30'),('Basis_dev_30s','Peer_0p5s')]
def raw_products(values):
    return np.column_stack([raw_interaction(values[a],values[b]) for a,b in PAIRS])
def dense_raw(values):
    missing=~np.isfinite(values)
    return np.column_stack([np.where(missing,0.,values),missing.astype(float)])
