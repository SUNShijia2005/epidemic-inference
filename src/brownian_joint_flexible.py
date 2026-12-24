"""Observation-only amortized joint Gaussian with learned scales and coupling.

Same generative model as brownian_joint_vae. No parameter labels, test data,
posterior teacher, calibration, or inference-time optimization are inputs.
"""
from brownian_joint_vae import *
from brownian_joint_coupled import Model as PreviousModel

class Model(PreviousModel):
    def __init__(self):
        super().__init__()
        # Global counts features complement the local convolutional encoder.
        self.global_head=nn.Sequential(nn.Linear(120,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,362))
        nn.init.zeros_(self.global_head[-1].weight)
        nn.init.zeros_(self.global_head[-1].bias)

    def forward(self,y):
        mu,U=self.parameters_for(y)
        f=(y.log1p()-self.base.base.center)/self.base.base.scale
        o=self.global_head(f)
        # Path-coordinate corrections avoid learning differences of noisy means.
        mu=mu+torch.cat([to_w(.1*o[:,:120]),.1*o[:,120:121]],-1)
        beta=B.log_path(mu[:,:120]).exp()
        alpha=(ALPHA_M+ALPHA_S*mu[:,120:121]).exp()
        physical=ALPHA_S*(alpha/beta).clamp(max=5)/B.INITIAL_SD
        c=torch.cat([to_w(physical+.1*o[:,121:241]),torch.zeros_like(mu[:,:1])],1)
        # Unlike I+UU^T, this family can expand as well as contract variance.
        diagonal=(.2*o[:,241:]).clamp(-6,6).exp()
        inverse=self.eye.expand(len(y),-1,-1).clone()
        inverse[:,:,-1]-=c
        Q=inverse.transpose(-1,-2)@(torch.diag_embed(diagonal)+U@U.transpose(-1,-2))@inverse
        return mu,torch.linalg.cholesky(Q)
