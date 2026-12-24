import sys,math
sys.path.insert(0,'src')
import torch
import brownian_joint_attention as A
import brownian_joint_conditional as C
import brownian_joint_iwae as I
from train_refinement_pilot import logq as reference_logq
torch.set_num_threads(1);torch.manual_seed(1410)
m=A.Model();m.load_state_dict(torch.load('results_brownian/joint_attention_20261013/attention/model.pt',weights_only=False)['model'])
y=C.J.simulate(3,1419999)['y'];params=m(y);w,base=I.draw(params,m.A,16);mu,L,k,s=params
q=I.logq(params,m.A,w);torch.testing.assert_close(q,reference_logq(m,y,w))
cov=torch.cholesky_inverse(L);z=(base[:,:,120]-mu[None,:,120])/cov[:,120,120].sqrt()[None]
standardized=torch.einsum('bij,sbi->sbj',L,base-mu[None])
expected=L.diagonal(dim1=-2,dim2=-1).log().sum(-1)[None]-.5*standardized.square().sum(-1)-.5*121*math.log(2*math.pi)-z.tanh()*s.sum(-1)[None]
torch.testing.assert_close(q,expected,atol=.002,rtol=1e-5)
loss=I.objective(m,y,16);loss.backward();assert torch.isfinite(loss)
assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
m.zero_grad();wake=I.wake_objective(m,y,64);wake.backward()
assert torch.isfinite(wake)
assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
assert m.global_head[-1].weight.grad.abs().sum()>0
# Independent analytic 1D Gaussian test: average standard reparameterized IWAE
# gradients and DReG gradients must agree within their Monte Carlo uncertainty.
torch.manual_seed(1411);eps=torch.randn(40000,16,dtype=torch.float64)
mu=torch.tensor(.4,dtype=torch.float64,requires_grad=True);ls=torch.tensor(-.3,dtype=torch.float64,requires_grad=True)
z=mu+ls.exp()*eps
lp=-.5*z.square();lq=-ls-.5*((z-mu)/ls.exp()).square();lw=lp-lq;weights=lw.detach().softmax(1)
# Per-group analytic standard total derivative and path-only DReG derivative.
standard_mu=(weights*(-z)).sum(1);standard_ls=(weights*(-z*ls.exp()*eps+1)).sum(1)
path=-z+(z-mu)/ls.exp().square()
dreg_mu=(weights.square()*path).sum(1);dreg_ls=(weights.square()*path*ls.exp()*eps).sum(1)
for a,b in [(standard_mu,dreg_mu),(standard_ls,dreg_ls)]:
 delta=(a-b).detach();assert abs(delta.mean())<6*delta.std()/math.sqrt(len(delta))
print('PASS: exact flow density, finite IWAE/wake neural gradients, Gaussian DReG expectation check')
