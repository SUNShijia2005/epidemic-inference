"""Single-forward temporal correction encoder; unchanged Brownian/SIR/ELBO.
No per-case optimization, no posterior teacher and no truth calibration.
"""
import torch
from torch import nn
from torch.nn import functional as F
import brownian_beta_vae as B
import brownian_precision_vae as P
from brownian_markov_vae import to_w

class Block(nn.Module):
    def __init__(self,dilation):
        super().__init__();self.net=nn.Sequential(nn.Conv1d(48,48,5,padding=2*dilation,dilation=dilation),nn.GroupNorm(6,48),nn.SiLU(),nn.Conv1d(48,48,1))
    def forward(self,x):return F.silu(x+self.net(x))

class Model(nn.Module):
    def __init__(self):
        super().__init__();self.base=P.Model()
        for p in self.base.parameters():p.requires_grad_(False)
        self.temporal=nn.Sequential(nn.Conv1d(7,48,5,padding=2),nn.SiLU(),*[Block(d) for d in [1,2,4,8]],nn.Conv1d(48,25,1))
        nn.init.zeros_(self.temporal[-1].weight);nn.init.zeros_(self.temporal[-1].bias)
        self.register_buffer('A',self.base.A.clone());self.register_buffer('eye',torch.eye(120))
    def parameters_for(self,y):
        with torch.no_grad():mu,U=self.base.parameters_for(y)
        x=(B.log_path(mu)-B.LOG_INITIAL)/B.INITIAL_SD
        logy=y.log1p();scaled=(logy-self.base.base.center)/self.base.base.scale
        slope=F.pad(logy.diff(dim=1),(1,0))
        smooth=F.avg_pool1d(F.pad(logy[:,None],(3,3),mode='replicate'),7,stride=1)[:,0]
        cum=(y.cumsum(1)*B.RHO**-1/B.H.N_POP).log1p()
        day=torch.linspace(-1,1,120,device=y.device).expand_as(y)
        total=y.sum(1,keepdim=True).log1p().expand_as(y)/10
        features=torch.stack([scaled,slope,smooth/5,cum,day,x,total],1)
        correction=self.temporal(features).transpose(1,2)
        return to_w(x+.1*correction[:,:,0]),U+.1*correction[:,:,1:]
    def forward(self,y):
        mu,U=self.parameters_for(y)
        return mu,torch.linalg.cholesky(self.eye+U@U.transpose(-1,-2))

predict=P.predict
