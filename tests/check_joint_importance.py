import sys
sys.path.insert(0,'src')
import numpy as np,torch
import brownian_joint_conditional as C
from diagnose_joint_importance import ExpandedAlpha,weighted_quantile,SOURCE
from train_refinement_pilot import logq
torch.set_num_threads(1);torch.manual_seed(104)
m=C.Model().double();m.load_state_dict(torch.load(SOURCE,weights_only=False)['model']);m=ExpandedAlpha(m);y=C.J.simulate(2,1049999)['y'].double()
mu,L,k,s=m(y);cov=torch.cholesky_inverse(L);dist=torch.distributions.MultivariateNormal(mu,precision_matrix=L@L.transpose(-1,-2));w=dist.sample((16,));z=C.transform(w,mu,cov,k,s,m.A)
expected=dist.log_prob(w)-((w[:,:,120]-mu[None,:,120])/cov[:,120,120].sqrt()[None]).tanh()*s.sum(-1)[None]
torch.testing.assert_close(logq(m,y,z),expected,rtol=1e-7,atol=1e-7)
x=np.array([[3.,1.],[1.,3.],[2.,2.]]);weights=np.array([[.1,.8],[.8,.1],[.1,.1]])
assert np.all(weighted_quantile(x,weights,.5)==1)
print('Expanded proposal density and weighted quantile checks: PASS')
