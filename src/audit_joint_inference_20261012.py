"""Counts-only local ELBO diagnostic. NEVER a deployed predictor or teacher.
Fixed pretrained posterior versus local mean-only and mean/scale optimization.
No truth labels or reference samples are read during optimization.
"""
import hashlib,json,time,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import brownian_joint_curved as J
from brownian_joint_elbo import Likelihood
OUT=Path('results_brownian/audit_20261012')

class Local(nn.Module):
    def __init__(self,mu,L,k,scales=False):
        super().__init__()
        self.register_buffer('mu0',mu.clone())
        self.register_buffer('C0',torch.linalg.solve_triangular(L.transpose(-1,-2),torch.eye(121,dtype=mu.dtype).expand(len(mu),-1,-1),upper=True))
        self.register_buffer('k',k.clone())
        self.delta=nn.Parameter(torch.zeros_like(mu));self.logscale=nn.Parameter(torch.zeros_like(mu),requires_grad=scales)
    def distribution(self):
        mu=self.mu0+(self.C0@self.delta[:,:,None]).squeeze(-1)
        C=self.C0*self.logscale.clamp(-3,3).exp()[:,None,:]
        return mu,C
    def objective(self,y,eps):
        mu,C=self.distribution();v=C[:,120,:].square().sum(-1)
        logdet=C.diagonal(dim1=-2,dim2=-1).log().sum(-1)
        kl=.5*(C.square().sum((-2,-1))+mu.square().sum(-1)-121-2*logdet)+self.k.square().sum(-1)*v.square()
        w=mu[None]+torch.einsum('bij,sbj->sbi',C,eps)
        shifted=(w[:,:,120]-mu[None,:,120]).square()-v[None]
        w=torch.cat([w[:,:,:120]+self.k[None]*shifted[:,:,None],w[:,:,120:]],-1)
        ll=Likelihood.apply(w.reshape(-1,121).contiguous(),y.repeat(len(eps),1)).reshape(len(eps),len(y))
        return kl-ll.mean(0)

@torch.no_grad()
def score(model,y):
    vals=[]
    for seed in range(519310,519318):
        g=torch.Generator().manual_seed(seed)
        eps=torch.randn(128,len(y),121,dtype=y.dtype,generator=g);eps=torch.cat([eps,-eps])
        vals.append(model.objective(y,eps))
    v=torch.stack(vals)
    return v.mean(0),v.std(0)/math.sqrt(len(v)),v

@torch.no_grad()
def alpha_summary(model):
    mu,C=model.distribution();v=J.ALPHA_S**2*C[:,120,:].square().sum(-1);m=J.ALPHA_M+J.ALPHA_S*mu[:,120]
    return {'mean':(m+.5*v).exp().numpy(),'width90':((m+1.644853627*v.sqrt()).exp()-(m-1.644853627*v.sqrt()).exp()).numpy()}

def main():
    torch.set_num_threads(1);torch.manual_seed(5193)
    path=Path('results_brownian/joint_alpha_curved/model.pt');digest=hashlib.sha256(path.read_bytes()).hexdigest()
    model=J.Model();model.load_state_dict(torch.load(path,weights_only=False)['model']);model.eval()
    # Only keep y; neither truth nor noiseless expected cases reach optimization.
    y=J.simulate(16,519201)['y'];np.save(OUT/'joint_diagnostic_counts.npy',y.numpy())
    with torch.no_grad():mu,L,k=model(y)
    y=y.double();mu=mu.double();L=L.double();k=k.double()
    protocol={'checkpoint_sha256':digest,'cases':16,'new_simulation_seed':519201,'steps':750,'draws':32,'evaluation_draws':2048,'arms':['mean_only','mean_and_scales'],'labels':False,'calibration':False,'purpose':'diagnostic only; not a new VAE result, not a teacher, not deployed','mean_only':'holds covariance and curvature fixed; tests encoder center optimization headroom','scales':'also changes Gaussian base innovation scales; broader local family, cannot isolate amortization from family flexibility'}
    (OUT/'joint_local_protocol.json').write_text(json.dumps(protocol,indent=2))
    initial=Local(mu,L,k);base,se,base_reps=score(initial,y);initial_alpha=alpha_summary(initial)
    results={'initial_mean_negative_elbo':float(base.mean()),'arms':{}}
    for arm in protocol['arms']:
        local=Local(mu,L,k,arm=='mean_and_scales');torch.manual_seed(519301)
        params=[{'params':[local.delta],'lr':.01}]
        if arm=='mean_and_scales':params.append({'params':[local.logscale],'lr':.003})
        opt=torch.optim.Adam(params);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,750,eta_min=.0001)
        start=time.time()
        for step in range(750):
            eps=torch.randn(16,len(y),121,dtype=y.dtype);eps=torch.cat([eps,-eps])
            loss=local.objective(y,eps).sum()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(local.parameters(),20);opt.step();sched.step()
            if (step+1)%250==0:print(arm,step+1,'seconds',time.time()-start,flush=True)
        end,endse,reps=score(local,y);gain=base-end;gain_se=(base_reps-reps).std(0)/math.sqrt(len(reps))
        a=alpha_summary(local)
        result={'negative_elbo_mean':float(end.mean()),'mean_elbo_improvement':float(gain.mean()),'median_elbo_improvement':float(gain.median()),'cases_improved':int((gain>0).sum()),'cases_improved_over_2mcse':int((gain>2*gain_se).sum()),'per_case_improvement':gain.tolist(),'paired_mc_standard_error':gain_se.tolist(),'mean_absolute_alpha_mean_change':float(np.abs(a['mean']-initial_alpha['mean']).mean()),'median_alpha_width_ratio_to_encoder':float(np.median(a['width90']/initial_alpha['width90']))}
        results['arms'][arm]=result;print(arm,result,flush=True)
        torch.save({'state':local.state_dict(),'protocol':protocol},OUT/f'local_diagnostic_{arm}.pt')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    results['production_checkpoint_unchanged']=True
    (OUT/'joint_inference_diagnostic.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()
