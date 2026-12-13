"""Required CMF submission interface for CryptoWave-GBM v1."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(name,'4')
import argparse
from datetime import date as date_type
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from cryptowave.inference import predict_day
from cryptowave.constants import TARGETS

def main():
    parser=argparse.ArgumentParser(description='CryptoWave-GBM v1: causal crypto perpetual forecasts')
    parser.add_argument('--data-dir',required=True,type=Path)
    parser.add_argument('--date',required=True)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if date_type.fromisoformat(args.date).isoformat()!=args.date:parser.error('Date must be YYYY-MM-DD')
    if not args.data_dir.is_dir():parser.error('Data directory does not exist')
    if args.threads<1:parser.error('threads must be positive')
    grid,pred=predict_day(args.data_dir,args.date,args.threads)
    table=pa.table(dict(ts=np.tile(grid,4),
        instrument=np.repeat(np.asarray(TARGETS),len(grid)),
        **{name:np.concatenate([pred[i][:,j] for i in TARGETS]) for j,name in enumerate(['pred_500ms','pred_2s','pred_8s'])}))
    assert table.num_rows==691200
    args.out.parent.mkdir(parents=True,exist_ok=True)
    pq.write_table(table,args.out,compression='zstd')
    print(f'{table.num_rows:,} rows -> {args.out}',flush=True)
if __name__=='__main__':main()
