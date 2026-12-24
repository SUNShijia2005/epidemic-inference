"""Single-forward full precision correction; unchanged generative model and ELBO."""
import torch
from torch import nn
import brownian_joint_conditional as C
class Model(C.Model):
    def __init__(self):
        super().__init__()
        self.precision_head=nn.Sequential(nn.Linear(120,128),nn.SiLU(),nn.Linear(128,121*122//2))
        nn.init.zeros_(self.precision_head[-1].weight);nn.init.zeros_(self.precision_head[-1].bias)
        self.register_buffer('precision_indices',torch.tril_indices(121,121))
    def forward(self,y):
        mu,L,k,s=super().forward(y)
        f=(y.log1p()-self.base.base.center)/self.base.base.scale
        raw=self.precision_head(f);B=raw.new_zeros(len(y),121,121)
        B[:,self.precision_indices[0],self.precision_indices[1]]=.1*torch.tanh(raw)
        diagonal=B.diagonal(dim1=-2,dim2=-1)
        B=B-torch.diag_embed(diagonal)+torch.diag_embed(diagonal.exp())
        return mu,L@B,k,s
objective=C.objective
predict=C.predict
