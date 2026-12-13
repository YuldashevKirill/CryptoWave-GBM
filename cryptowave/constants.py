import numpy as np
import pandas as pd
TARGETS=['BTCUSDT_PERP','ETHUSDT_PERP','SOLUSDT_PERP','1000PEPEUSDT_PERP']
HORIZONS=['y_500ms','y_2s','y_8s']
QCOL=['ts','bid_px','ask_px','bid_qty','ask_qty']
BID_BUCKETS=[f'bid_v{k:02d}' for k in range(1,12)]
ASK_BUCKETS=[f'ask_v{k:02d}' for k in range(1,12)]
EPS_Q=1e-8
EPS_R=1e-12
SIGNALS=['returns','own_OI','own_OFI','peer_OI']
WARMUP_MS=65000
ENERGY_EPS=1e-12
CANDIDATES=([f'W1_{s}_D{j}' for s in SIGNALS for j in range(1,8)]+
 [f'W2_{s}_{kind}_{window}' for s in SIGNALS for window in [128,512] for kind in ['fast','slow','entropy']]+
 [f'W3_{s}_{kind}' for s in SIGNALS for kind in ['alignment','fast_shock','slow_shock']]+
 [f'W4_{j:02d}' for j in range(1,9)])
PARENT='parent_peer_OI_change_100ms'
FEATURES=CANDIDATES+[PARENT]
