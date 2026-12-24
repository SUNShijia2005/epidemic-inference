"""Check grouped scoring on transparent synthetic intervals, without model tuning."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from evaluate_brownian_joint_repeat import grouping,diagnostic
n=6;y=torch.zeros(n,120)
for i,day in enumerate([2,15,42,60,85,110]):y[i,day]=i+1
masks=grouping(y,[2,4])
for group in masks.values():
 assert np.array_equal(np.stack(list(group.values())).sum(0),np.ones(n))
a=torch.tensor([.1,.15,.18,.2,.25,.3]);b=torch.ones(n,120)
p={'alpha_mean':a.clone(),'beta_mean':b.clone(),'alpha_lo90':a-.01,'alpha_hi90':a+.01,'beta_lo90':b-.1,'beta_hi90':b+.1}
p['alpha_lo90'][0]=.11;p['alpha_hi90'][0]=.12
p['beta_hi90'][5,:30]=.9;p['beta_lo90'][5,:30]=.8
r=diagnostic({'alpha':a,'beta':b},p,masks)
assert r['case_total']['low']['alpha_coverage90']==.5
assert r['case_total']['high']['beta_coverage90']==.875
assert r['miss_direction']['alpha_true_below_interval']==1/6
assert abs(r['miss_direction']['beta_true_above_interval']-30/720)<1e-10
assert r['case_total']['low']['alpha_rmse']==0
print('Disjoint count groups, known coverage, RMSE and miss directions: PASS')
