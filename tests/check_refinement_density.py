import sys,math
sys.path.insert(0,'src')
import torch
import brownian_joint_conditional as C
from train_refinement_pilot import logq
torch.set_num_threads(1);torch.manual_seed(911)
m=C.Model().double();m.load_state_dict(torch.load('results_brownian/joint_conditional_20261013/conditional/model.pt',weights_only=False)['model']);y=C.J.simulate(2,911001)['y'].double()
mu,L,k,s=m(y);cov=torch.cholesky_inverse(L);base=torch.distributions.MultivariateNormal(mu,precision_matrix=L@L.transpose(-1,-2));w=base.sample((8,));z=C.transform(w,mu,cov,k,s,m.A);za=(w[:,:,120]-mu[None,:,120])/cov[:,120,120].sqrt()[None]
expected=base.log_prob(w)-za.tanh()*s.sum(-1)[None]
torch.testing.assert_close(logq(m,y,z),expected,rtol=1e-7,atol=1e-7)
loss=-logq(m,y,z.detach()).mean();loss.backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
print('Inverse-transform density and distillation gradients: PASS')
