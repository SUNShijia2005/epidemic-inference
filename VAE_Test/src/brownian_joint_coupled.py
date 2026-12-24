"""Joint Gaussian with an alpha-beta shear to express growth-rate confounding.
This changes the variational family, not the SIR model or its prior.
"""
from brownian_joint_vae import *
from brownian_joint_vae import Model as InitialModel

class Model(InitialModel):
    def forward(self,y):
        mu,U=self.parameters_for(y)
        # If beta-alpha is approximately fixed, d(log beta)/d(z_alpha)
        # is approximately ALPHA_S*alpha/beta. It is only a posterior coordinate choice.
        beta=B.log_path(mu[:,:120]).exp()
        alpha=(ALPHA_M+ALPHA_S*mu[:,120:121]).exp()
        derivative=ALPHA_S*(alpha/beta).clamp(max=5)/B.INITIAL_SD
        c=torch.cat([to_w(derivative),torch.zeros_like(mu[:,:1])],1)
        # Invertible centered shear: z_beta = v_beta + c*(v_alpha-mu_alpha).
        # det(S)=1, Q_z=S^{-T} Q_v S^{-1}; general exact Gaussian KL still applies.
        inverse=self.eye.expand(len(y),-1,-1).clone()
        inverse[:,:,-1]-=c
        Q=inverse.transpose(-1,-2)@(self.eye+U@U.transpose(-1,-2))@inverse
        return mu,torch.linalg.cholesky(Q)
