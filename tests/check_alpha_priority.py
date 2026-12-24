import sys,torch
sys.path.insert(0,'src')
import brownian_joint_attention as A
import brownian_joint_conditional as C
import brownian_joint_iwae as I
from train_alpha_priority import objective,SOURCE
torch.set_num_threads(1);torch.manual_seed(1510);m=A.Model();m.load_state_dict(torch.load(SOURCE,weights_only=False)['model']);y=C.J.simulate(3,1519999)['y']
torch.manual_seed(77);a=objective(m,y,16,0);ga=torch.autograd.grad(a,m.global_head[-1].weight)
torch.manual_seed(77);b=I.wake_objective(m,y,16);gb=torch.autograd.grad(b,m.global_head[-1].weight)
torch.testing.assert_close(a,b);torch.testing.assert_close(ga[0],gb[0])
loss=objective(m,y,32,4);loss.backward();assert torch.isfinite(loss)
assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
mu,L,_,_=m(y);v=torch.cholesky_inverse(L)[:,120,120];w=torch.randn(5,3)
q=-.5*((w-mu[None,:,120]).square()/v[None]+v.log()[None]+torch.log(torch.tensor(2*torch.pi)))
torch.testing.assert_close(q,torch.distributions.Normal(mu[:,120],v.sqrt()).log_prob(w))
print('PASS: zero-weight wake equivalence and gradients; alpha marginal density; finite priority gradients')
