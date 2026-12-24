import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import torch
from scipy.special import gammaln
from joint_brownian_reference import JointPosterior
from brownian_joint_elbo import compiled
import brownian_joint_vae as J
torch.set_num_threads(1)
y=J.simulate(3,520901)['y'].double().numpy();w=np.random.default_rng(5209).normal(size=(3,121))*.2
p=JointPosterior(y);lp,g=p(w);l,g0=compiled(w,y)
constant=(gammaln(y+10)-gammaln(y+1)-gammaln(10)+10*np.log(10)).sum(1)
np.testing.assert_allclose(lp,l-constant-.5*(w*w).sum(1),rtol=1e-10,atol=1e-8)
np.testing.assert_allclose(g,g0-w,rtol=1e-10,atol=1e-10)
# Check transformed posterior gradients, including unknown alpha.
A=np.eye(121)[None].repeat(3,0);A[:,0,120]=.4
v=w.copy();z=np.einsum('bij,bj->bi',A,v)
_,gw=p(z);gv=np.einsum('bij,bi->bj',A,gw)
for j in [0,60,120]:
 x=v.copy();x[:,j]+=1e-5;z1=np.einsum('bij,bj->bi',A,x)
 x=v.copy();x[:,j]-=1e-5;z2=np.einsum('bij,bj->bi',A,x)
 fd=(p(z1)[0]-p(z2)[0])/2e-5
 np.testing.assert_allclose(fd,gv[:,j],rtol=2e-5,atol=2e-4)
x=w.copy();x[0,0]=np.nan;l,g=p(x);assert l[0]==-np.inf and np.isfinite(l[1:]).all()
print('Same-model likelihood+121D prior, transformed gradients and invalid-proposal rejection: PASS')
