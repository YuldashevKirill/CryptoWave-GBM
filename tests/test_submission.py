
"""Submission tests; stdlib unittest avoids extra runtime dependencies."""
from pathlib import Path
import sys,unittest,json,hashlib,tempfile,subprocess
import numpy as np
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cryptowave.market import asof,lag,rolling_sum
from cryptowave.wavelets import transform
from cryptowave.constants import SIGNALS,TARGETS
class SubmissionTests(unittest.TestCase):
    def test_artifact_checksums(self):
        manifest=json.loads((ROOT/'model_manifest.json').read_text())
        for rel,expected in manifest['files'].items():
            self.assertEqual(hashlib.sha256((ROOT/rel).read_bytes()).hexdigest(),expected,rel)
    def test_twelve_model_schemas(self):
        import lightgbm as lgb
        n=0
        for p in (ROOT/'models').glob('*/*_features.json'):
            cols=json.loads(p.read_text());self.assertTrue(all(c['group']!='E3' for c in cols))
            h=p.stem.removesuffix('_features')
            m=lgb.Booster(model_str=(p.parent/(h+'.txt')).read_text())
            self.assertEqual(m.num_feature(),len(cols));n+=1
        self.assertEqual(n,12)
    def test_asof_never_reads_future(self):
        np.testing.assert_array_equal(asof(np.array([0,200]),np.array([3.,99.]),np.array([0,100,200])),[3,3,99])
    def test_trailing_windows(self):
        x=np.arange(100,dtype=float)
        np.testing.assert_array_equal(lag(x,3)[3:],x[:-3])
        np.testing.assert_array_equal(rolling_sum(x,5)[4:],[sum(x[j-4:j+1]) for j in range(4,len(x))])
    def test_wavelet_prefix_and_future_mutation(self):
        rng=np.random.default_rng(42);signals={k:rng.normal(size=1600) for k in SIGNALS}
        p=rng.normal(size=1600);full=transform(signals,p,p,p)
        for cut in [1,129,651,1007]:
            short=transform({k:v[:cut] for k,v in signals.items()},p[:cut],p[:cut],p[:cut])
            np.testing.assert_allclose(full[:cut],short,rtol=1e-12,atol=1e-12,equal_nan=True)
            changed={k:v.copy() for k,v in signals.items()}
            for v in changed.values():v[cut:]=np.nan
            q=p.copy();q[cut:]=1000
            alt=transform(changed,q,q,q)
            np.testing.assert_allclose(full[:cut],alt[:cut],rtol=1e-12,atol=1e-12,equal_nan=True)
    def test_cli_empty_day_from_other_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);data=d/'data';data.mkdir();out=d/'pred.parquet'
            p=subprocess.run([sys.executable,'-B',str(ROOT/'predict.py'),'--data-dir',str(data),
                '--date','2026-09-20','--out',str(out)],cwd=d,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            f=pq.read_table(out)
            self.assertEqual(f.num_rows,691200)
            self.assertEqual(f.column_names,['ts','instrument','pred_500ms','pred_2s','pred_8s'])
            for col in ['pred_500ms','pred_2s','pred_8s']:self.assertTrue((f[col].to_numpy()==0).all())
            self.assertEqual(set(f['instrument'].to_pylist()),set(TARGETS))
if __name__=='__main__':unittest.main()
