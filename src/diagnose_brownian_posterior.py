"""Local VI diagnostic, not an amortized prediction method or exact reference."""
import json
from pathlib import Path
import torch
from torch import nn
import brownian_beta_vae as B

OUT=Path('results_brownian/continuation')

class Local(nn.Module):
    def __init__(self,mu,sd,u,full=False):
        super().__init__();self.full=full;self.mu=nn.Parameter(mu.clone())
        if full:
            chol=torch.linalg.cholesky(torch.diag_embed(sd.square())+u@u.transpose(-1,-2))
            self.off=nn.Parameter(chol.tril(-1));self.logsd=nn.Parameter(chol.diagonal(dim1=-2,dim2=-1).log())
        else:
            self.logsd=nn.Parameter(sd.log());self.u=nn.Parameter(u.clone())
    def moments(self):
        sd=self.logsd.clamp(-8,2).exp()
        if self.full:return sd,self.off.tril(-1)+torch.diag_embed(sd)
        return sd,self.u
    def objective(self,y,draws):
        sd,v=self.moments();e=torch.randn(draws,len(y),B.DAYS)
        if self.full:
            w=self.mu+torch.einsum('bij,sbj->sbi',v,e)
            kl=.5*(self.mu.square().sum(-1)+v.square().sum((-1,-2))-B.DAYS-2*sd.log().sum(-1))
        else:
            r=torch.randn(draws,len(y),B.RANK)
            w=self.mu+sd*e+torch.einsum('btr,sbr->sbt',v,r);kl=B.kl(self.mu,sd,v)
        mean=B.observation_mean(w.reshape(-1,B.DAYS))
        ll=B.H.nb_log_prob(y.repeat(draws,1),mean,y.new_tensor(B.H.NB_K)).sum(-1).reshape(draws,-1).mean(0)
        return (kl-ll).mean()
    @torch.no_grad()
    def coverage(self,truth):
        sd,v=self.moments();weights=sd.new_full((B.DAYS,),B.SIGMA);weights[0]=B.INITIAL_SD
        if self.full:var=(v*weights[None,:,None]).cumsum(1).square().sum(-1)
        else:var=(sd*weights).square().cumsum(-1)+(v*weights[None,:,None]).cumsum(1).square().sum(-1)
        lm=B.log_path(self.mu);lo=(lm-1.644853627*var.sqrt()).exp();hi=(lm+1.644853627*var.sqrt()).exp()
        return {'coverage90':((truth>=lo)&(truth<=hi)).float().mean().item(),
            'rmse':((lm+.5*var).exp()-truth).square().mean().sqrt().item()}

@torch.no_grad()
def score(local,y):
    with torch.random.fork_rng():
        torch.manual_seed(85005)
        scores=[local.objective(y,32).item() for _ in range(8)]
    return sum(scores)/len(scores)

def main():
    torch.set_num_threads(1)
    selected=json.loads((OUT/'selection.json').read_text())['selected']
    ck=torch.load(OUT/selected/'model.pt',weights_only=False)
    model=B.Model();model.load_state_dict(ck['model']);model.eval()
    data=B.simulate(32,85004)
    with torch.no_grad():mu,sd,u=model(data['y'])
    result={}
    for full in [False,True]:
        name='full_covariance' if full else 'same_rank8_family'
        torch.manual_seed(85);local=Local(mu,sd,u,full)
        start=score(local,data['y']);before=local.coverage(data['beta'])
        opt=torch.optim.Adam(local.parameters(),lr=.003)
        for step in range(200):
            loss=local.objective(data['y'],16)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite diagnostic objective')
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(local.parameters(),10);opt.step()
        result[name]={'initial_negative_elbo':start,'final_negative_elbo':score(local,data['y']),
            'before':before,'after':local.coverage(data['beta'])}
        print(name,result[name],flush=True)
    (OUT/'local_diagnostic.json').write_text(json.dumps({'seed':85004,'curves':32,'steps':200,'draws':16,
        'selected_encoder':selected,'results':result,'limitation':'Local per-curve optimization; not one encoder pass, not exact posterior, small independent diagnostic set.'},indent=2))
    with (OUT/'REPORT.md').open('a') as f:
        f.write('\n## Local diagnosis of the posterior\n\nOn another 32 new curves (seed 85004), starting from the output of the chosen encoder, the original rank8 Gaussian posterior and a full-covariance Gaussian posterior were each optimized for 200 steps. Only the ELBO of the cases is optimized; the true values are used only in the evaluation before and after. This is a diagnosis by curve-by-curve optimization, not inference with one pass of the encoder, and not an exact posterior reference.\n\n```json\n'+json.dumps(result,indent=2)+'\n```\n')

if __name__=='__main__':main()
