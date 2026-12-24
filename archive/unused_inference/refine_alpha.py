"""Refine the two-parameter variational posterior per outbreak, with decoder frozen.
No true parameter labels enter optimization. Saves before/after test evaluation.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import experiment_alpha as E
import sir_hybrid_vae as H


def refine(model,x,y,steps=400,samples=32,seed=42):
    torch.manual_seed(seed)
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    with torch.no_grad():mu,L,mr,lv=model.enc(x)
    mu=nn.Parameter(mu.clone()); logdiag=nn.Parameter(L.diagonal(dim1=1,dim2=2).log().clone())
    off=nn.Parameter(L[:,1,0].clone());mr=nn.Parameter(mr.clone());lv=nn.Parameter(lv.clone())
    opt=torch.optim.Adam([mu,logdiag,off,mr,lv],lr=.025)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.001)
    history=[];n=len(x)
    for step in range(steps):
        L=torch.diag_embed(logdiag.exp());L=L.clone();L[:,1,0]=off
        q=torch.distributions.MultivariateNormal(mu,scale_tril=L)
        zp=q.rsample((samples,))
        zr=mr[None,:,:]+(.5*lv).exp()[None,:,:]*torch.randn(samples,n,model.z_res_dim)
        lam=model.decode(zp.reshape(-1,2),zr.reshape(samples*n,model.z_res_dim))
        ll=H.nb_log_prob(y.repeat(samples,1),lam,model.log_k.exp()).sum(1).reshape(samples,n).mean(0)
        loss=(-ll+H.kl_mvn_std(mu,L)+H.kl_std_normal(mr,lv)).mean()
        opt.zero_grad();loss.backward();opt.step();sched.step()
        if step%100==0 or step==steps-1:
            print('refine',step+1,'negative ELBO',loss.item(),flush=True)
            history.append([step+1,loss.item()])
    with torch.no_grad():
        L=torch.diag_embed(logdiag.exp());L[:,1,0]=off
        z=torch.distributions.MultivariateNormal(mu,scale_tril=L).sample((2000,))
        pd=torch.exp(z*z.new_tensor([H.LOG_BETA_S,H.LOG_ALPHA_S])+z.new_tensor([H.LOG_BETA_M,H.LOG_ALPHA_M])).numpy()
    return pd,{'mu':mu.detach(),'L':L.detach(),'mu_res':mr.detach(),'logvar_res':lv.detach()},history


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',default='results_alpha/diagnostic_matched.pt')
    ap.add_argument('--eval_seed',type=int,default=None,help='Independent evaluation dataset; no retraining')
    ap.add_argument('--steps',type=int,default=400);ap.add_argument('--samples',type=int,default=32)
    ap.add_argument('--out',default='results_alpha/refined');a=ap.parse_args()
    torch.set_num_threads(1)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);cfg=ck['config']
    model=E.TwoParameterVAE(ck['scale']);model.load_state_dict(ck['model'])
    y,truth,_,_=E.make_data(cfg['n_train']+300+cfg['n_test'],cfg['seed'])
    y=y[:cfg['n_test']];truth=truth[:cfg['n_test']]
    if a.eval_seed is not None:
        y,truth,_,_=E.make_data(cfg['n_test'],a.eval_seed)
    m,s=ck['x_scaler'];x=(torch.log1p(y)-m)/s
    torch.manual_seed(2026);before=E.metrics(E.draws(model,x),truth.numpy())
    pd,posterior,hist=refine(model,x,y,a.steps,a.samples)
    result={'config':vars(a),'data_config':cfg,'fixed_rho':.1,'fixed_k':10,
            'before':before,'after':E.metrics(pd,truth.numpy()),'loss_history':hist,
            'note':'Per-outbreak ELBO optimization with frozen decoder; truth used only for evaluation.'}
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out+'.json').write_text(json.dumps(result,indent=2))
    torch.save(posterior,a.out+'_posterior.pt')
    np.savez(a.out+'_evaluation.npz',draws=pd,truth=truth.numpy(),y=y.numpy())
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
