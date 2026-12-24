import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from calibrate_brownian_intervals import fit_quantiles,apply
# 19 calibration curves -> ceil(20*.9)=18th ordered score, at each fixed day.
p={'beta_mean':torch.ones(19,120),'beta_lo90':torch.full((19,120),-1.644853627).exp(),
   'beta_hi90':torch.full((19,120),1.644853627).exp()}
truth=(torch.arange(19)[:,None].expand(-1,120)*.1).exp()
q=fit_quantiles(p,truth);torch.testing.assert_close(q,torch.full((120,),1.7))
r=apply(p,q);torch.testing.assert_close(r['beta_lo90'],torch.full((19,120),-1.7).exp())
torch.testing.assert_close(r['beta_hi90'],torch.full((19,120),1.7).exp())
assert r['beta_mean'] is p['beta_mean']
print('Conformal finite-sample rank, interval transform and unchanged point estimate: PASS')
