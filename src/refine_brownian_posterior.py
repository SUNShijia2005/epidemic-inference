"""Same-family per-case observation ELBO optimization, no truth or MCMC teacher.
Compare mean-only and joint mean/rank-24 precision optimization from same encoder.
"""
import json,time,math,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.special import gammaln
import brownian_beta_vae as B
import brownian_precision_vae as P
from brownian_mcmc import Posterior
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_brownian/local_precision'
OBS=ROOT/'results_brownian/mcmc/reference/observations.npy'

class Likelihood(torch.autograd.Function):
    @staticmethod
    def forward(ctx,w,posterior,constant):
        lp,g=posterior(w.detach().numpy())
        grad=torch.from_numpy(g)+w.detach()
        ctx.save_for_backward(grad)
        return torch.from_numpy(lp)+.5*w.detach().square().sum(-1)+constant
    @staticmethod
    def backward(ctx,output_grad):
        grad,=ctx.saved_tensors
        return output_grad[:,None]*grad,None,None

class Local(nn.Module):
    def __init__(self,mu,U):
        super().__init__()
        self.register_buffer('mu0',mu.clone())
        L=torch.linalg.cholesky(torch.eye(120,dtype=mu.dtype)+U@U.transpose(-1,-2))
        self.register_buffer('A0',torch.linalg.solve_triangular(L.transpose(-1,-2),torch.eye(120,dtype=mu.dtype).expand(len(mu),-1,-1),upper=True))
        self.delta=nn.Parameter(torch.zeros_like(mu));self.U=nn.Parameter(U.clone())
    def forward(self):
        mu=self.mu0+torch.einsum('bij,bj->bi',self.A0,self.delta)
        L=torch.linalg.cholesky(torch.eye(120,dtype=mu.dtype)+self.U@self.U.transpose(-1,-2))
        return mu,L
    def objective(self,eps,post,constant):
        mu,L=self();n=len(mu);draws=eps.shape[-1]
        cov=torch.cholesky_inverse(L)
        kl=.5*(cov.diagonal(dim1=-2,dim2=-1).sum(-1)+mu.square().sum(-1)-120+2*L.diagonal(dim1=-2,dim2=-1).log().sum(-1))
        w=mu[None]+torch.linalg.solve_triangular(L.transpose(-1,-2),eps,upper=True).permute(2,0,1)
        ll=Likelihood.apply(w.reshape(-1,120).contiguous(),post,constant).reshape(draws,n).mean(0)
        return kl-ll

def context(y,draws):
    ys=np.tile(y,(draws,1));c=(gammaln(ys+10)-gammaln(ys+1)-gammaln(10)+10*np.log(10)).sum(1)
    return Posterior(ys),torch.tensor(c,dtype=torch.float64)

@torch.no_grad()
def score(model,y,seed=111003):
    post,c=context(y,128);values=[]
    g=torch.Generator().manual_seed(seed)
    for _ in range(8):
        e=torch.randn(len(y),120,64,dtype=torch.float64,generator=g);e=torch.cat([e,-e],-1)
        values.append(model.objective(e,post,c))
    values=torch.stack(values)
    return values.mean(0),values.std(0,unbiased=True)/math.sqrt(len(values))


def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir(parents=True);torch.set_num_threads(1)
    y=np.load(OBS);encoder=P.Model();checkpoint=ROOT/'results_brownian/precision/model.pt'
    encoder.load_state_dict(torch.load(checkpoint,weights_only=False)['model']);encoder.eval()
    with torch.no_grad():
        yy=torch.tensor(y);mu,L=encoder(yy)
        o=encoder.net((yy.log1p()-encoder.base.center)/encoder.base.scale)
        U=encoder.U0+o[:,120:].reshape(-1,120,P.RANK)
    mu=mu.double();U=U.double()
    protocol={'cases':len(y),'steps_per_arm':1500,'draws':32,'arms':['mean_only','mean_and_precision'],
        'selection':'per-case lowest observation negative ELBO at 0/500/1000/1500, independent Monte Carlo stream',
        'family':'same Gaussian precision I+UU.T, U rank24','labels':False,'mcmc_training':False,
        'seed':111,'mean_learning_rate':.01,'precision_learning_rate':.002,
        'observation_sha256':hashlib.sha256(OBS.read_bytes()).hexdigest(),
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    initial=Local(mu,U);base,base_se=score(initial,y)
    torch.save({'mu':mu,'U':U,'negative_elbo':base,'negative_elbo_se':base_se},OUT/'initial.pt')
    post,c=context(y,32)
    for arm in protocol['arms']:
        torch.manual_seed(111);local=Local(mu,U)
        local.U.requires_grad_(arm=='mean_and_precision')
        groups=[{'params':[local.delta],'lr':.01}]
        if local.U.requires_grad:groups.append({'params':[local.U],'lr':.002})
        opt=torch.optim.Adam(groups);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1500,eta_min=.0001)
        best=base.clone();best_mu=mu.clone();best_u=U.clone();chosen=torch.zeros(len(y),dtype=torch.int64)
        history=[];start=time.time()
        for step in range(1500):
            e=torch.randn(len(y),120,16,dtype=torch.float64);e=torch.cat([e,-e],-1)
            loss=local.objective(e,post,c).sum()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite observation ELBO')
            opt.zero_grad();loss.backward();opt.step();sched.step()
            if (step+1)%250==0:
                row={'step':step+1,'seconds':time.time()-start,'training_negative_elbo_mean':loss.item()/len(y)}
                if (step+1)%500==0:
                    val,se=score(local,y);improved=val<best
                    with torch.no_grad():
                        current_mu,_=local();best_mu[improved]=current_mu[improved];best_u[improved]=local.U[improved];best[improved]=val[improved];chosen[improved]=step+1
                    row['evaluation_negative_elbo_mean']=val.mean().item()
                history.append(row);print(arm,row,flush=True)
                (OUT/(arm+'_history.json')).write_text(json.dumps(history,indent=2))
        selected=Local(best_mu,best_u);scoreval,se=score(selected,y)
        torch.save({'mu':best_mu,'U':best_u,'negative_elbo':scoreval,'negative_elbo_se':se,'chosen_step':chosen,'protocol':protocol},OUT/(arm+'.pt'))
    print('Observation-only optimization complete; MCMC samples and true beta were not read.',flush=True)

if __name__=='__main__':main()
