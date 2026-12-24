"""Content-dependent full-series context; unchanged conditional posterior and ELBO."""
import torch
from torch import nn
import brownian_joint_conditional as C
objective=C.objective
predict=C.predict

class Model(C.Model):
    def __init__(self):
        super().__init__()
        self.context_norm=nn.LayerNorm(48)
        self.context_attention=nn.MultiheadAttention(48,4,dropout=0,batch_first=True)
        # Exact warm start: only the context output is initially zero.
        nn.init.zeros_(self.context_attention.out_proj.weight)
        nn.init.zeros_(self.context_attention.out_proj.bias)
    def temporal_context(self,h):
        x=self.context_norm(h.transpose(1,2))
        context,_=self.context_attention(x,x,x,need_weights=False)
        return h+context.transpose(1,2)
