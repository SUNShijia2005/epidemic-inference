import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
import brownian_beta_vae as B
from diagnose_brownian_posterior import Local

torch.set_num_threads(1);torch.manual_seed(91)
mu=torch.randn(3,120)*.1;sd=torch.rand(3,120)*.3+.1;u=torch.randn(3,120,8)*.03
low=Local(mu,sd,u);full=Local(mu,sd,u,True)
s,L=full.moments()
torch.testing.assert_close(L@L.transpose(-1,-2),torch.diag_embed(sd.square())+u@u.transpose(-1,-2))
exact=.5*(mu.square().sum(-1)+L.square().sum((-1,-2))-120-2*s.log().sum(-1))
torch.testing.assert_close(exact,B.kl(mu,sd,u))
truth=B.simulate(3,91001)['beta']
a=low.coverage(truth);b=full.coverage(truth)
assert abs(a['rmse']-b['rmse'])<1e-6 and a['coverage90']==b['coverage90']
y=B.simulate(3,91002)['y'];loss=full.objective(y,4);loss.backward()
assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in full.parameters())
print('Full covariance initialization, KL, propagated moments and gradients: PASS')
