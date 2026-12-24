"""Amortized two-parameter posterior learned from TRAINING-only SIR grid posteriors.
Inference is one neural-network forward pass, without SIR/grid/optimization.
Known rho=.1 and k=10; this is a posterior-distillation control, not ordinary ELBO.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import experiment_alpha as E
import sir_hybrid_vae as H

TRAIN_SEED=3101
VAL_SEED=3102
TEST_SEED=3103

class DirectEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.zeros(240))
        self.register_buffer('scale',torch.ones(240))
        self.net=nn.Sequential(nn.Linear(240,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU())
        self.head=nn.Linear(128,5)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    @staticmethod
    def features(y):return torch.cat([torch.log1p(y),torch.sqrt(y)],1)

    def fit_scaler(self,y):
        f=self.features(y)
        self.center.copy_(f.mean(0));self.scale.copy_(f.std(0).clamp(min=.1))

    def forward(self,y):
        f=(self.features(y)-self.center)/self.scale
        o=self.head(self.net(f))
        mu=o[:,:2]
        L=torch.diag_embed(torch.exp(o[:,2:4].clamp(-5,2)))
        L=L.clone();L[:,1,0]=o[:,4]
        return mu,L


@torch.no_grad()
def numerical_targets(y,size=301,span=5.,return_marginals=False):
    """Posterior moments from observed y only; true parameters are not arguments.
    Compute in blocks to bound memory even for large training datasets.
    """
    axis=torch.linspace(-span,span,size,dtype=torch.float64)
    z=torch.stack(torch.meshgrid(axis,axis,indexing='ij'),-1).reshape(-1,2)
    moments=torch.cat([z,z[:,0:1]**2,z[:,0:1]*z[:,1:2],z[:,1:2]**2],1)
    th=torch.exp(z.float()*torch.tensor([H.LOG_BETA_S,H.LOG_ALPHA_S])+torch.tensor([H.LOG_BETA_M,H.LOG_ALPHA_M]))
    a=[];b=[]
    for ix in torch.arange(len(z)).split(4096):
        mean=(H.sir_incidence(th[ix,0],th[ix,1])*.1).clamp(min=1e-6).double()
        a.append(mean.log()-(mean+10.).log())
        b.append(-10.*(mean+10.).log().sum(1)-.5*z[ix].square().sum(1))
    A=torch.cat(a).T.contiguous();B=torch.cat(b)
    edge=z.abs().max(1).values>=span-2*span/(size-1)
    means=[];covs=[];edges=[];physical=[];cdfs=[]
    th=th.double();pv=torch.cat([th,(th[:,0]/th[:,1])[:,None]],1)
    values=torch.cat([pv,pv.square()],1)
    for ix in torch.arange(len(y)).split(32):
        w=torch.softmax(y[ix].double()@A+B,1)
        m=w@moments;mu=m[:,:2]
        cov=torch.stack([m[:,2]-mu[:,0]**2,m[:,3]-mu[:,0]*mu[:,1],m[:,3]-mu[:,0]*mu[:,1],m[:,4]-mu[:,1]**2],1).reshape(-1,2,2)
        cov=cov+torch.eye(2,dtype=cov.dtype)*1e-9
        means.append(mu.float());covs.append(cov.float());edges.append(w[:,edge].sum(1).float())
        physical.append((w@values).float())
        if return_marginals:
            joint=w.reshape(-1,size,size)
            cdfs.append(torch.stack([joint.sum(2).cumsum(1),joint.sum(1).cumsum(1)],1).float())
    result={'mu':torch.cat(means),'cov':torch.cat(covs),'edge_mass':torch.cat(edges),'physical_moments':torch.cat(physical),'size':size,'span':span}
    if return_marginals:result.update(axis=axis.float(),marginal_cdf=torch.cat(cdfs))
    return result


def forward_kl(mu,L,target_mu,target_cov):
    inv=torch.cholesky_inverse(L)
    delta=mu-target_mu
    trace=(inv*target_cov.transpose(1,2)).sum((1,2))
    quad=torch.einsum('bi,bij,bj->b',delta,inv,delta)
    logdetq=2*L.diagonal(dim1=1,dim2=2).log().sum(1)
    logdett=torch.linalg.slogdet(target_cov)[1]
    return .5*(trace+quad-2+logdetq-logdett)


@torch.no_grad()
def posterior_samples(model,y,n=4000):
    mu,L=model(y)
    z=torch.distributions.MultivariateNormal(mu,scale_tril=L).sample((n,))
    return torch.exp(z*z.new_tensor([H.LOG_BETA_S,H.LOG_ALPHA_S])+z.new_tensor([H.LOG_BETA_M,H.LOG_ALPHA_M])).numpy()


def train(out,ntrain=12000,epochs=160):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    # Generate no test data before selecting the checkpoint.
    yr,_,_,_=E.make_data(ntrain,TRAIN_SEED)
    yv,_,_,_=E.make_data(1000,VAL_SEED)
    cache=out/'training_targets.pt'
    if cache.exists():
        data=torch.load(cache,weights_only=False)
        assert data['n_train']==ntrain and data['train_seed']==TRAIN_SEED
        tr,tv=data['train'],data['validation']
    else:
        print('Training posterior targets (no true parameter labels)',flush=True)
        tr=numerical_targets(yr)
        print('Validation posterior targets',flush=True)
        tv=numerical_targets(yv,size=401,span=5.)
        torch.save({'n_train':ntrain,'train_seed':TRAIN_SEED,'val_seed':VAL_SEED,'train':tr,'validation':tv},cache)
    torch.manual_seed(7);model=DirectEncoder();model.fit_scaler(yr)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=1e-5)
    best=float('inf');hist=[]
    for epoch in range(epochs):
        model.train();total=0
        for ix in torch.randperm(ntrain).split(256):
            mu,L=model(yr[ix]);loss=forward_kl(mu,L,tr['mu'][ix],tr['cov'][ix]).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),10);opt.step()
            total+=loss.item()*len(ix)
        sch.step();model.eval()
        with torch.no_grad():
            mu,L=model(yv);val=forward_kl(mu,L,tv['mu'],tv['cov']).mean().item()
            mean_err=(mu-tv['mu']).square().mean().sqrt().item()
        hist.append({'epoch':epoch+1,'train_kl':total/ntrain,'validation_kl':val,'validation_mean_rmse_z':mean_err})
        if val<best:
            best=val
            torch.save({'model':model.state_dict(),'selected_epoch':epoch+1,'validation_kl':val,
                        'train_seed':TRAIN_SEED,'val_seed':VAL_SEED,'n_train':ntrain,'epochs':epochs,
                        'fixed_rho':.1,'fixed_k':10.,'objective':'KL(grid posterior || Gaussian encoder), moment distillation'},out/'encoder.pt')
        if epoch%20==0 or epoch==epochs-1:print(hist[-1],flush=True)
    (out/'training_history.json').write_text(json.dumps(hist,indent=2))
    print('Selected using validation KL only:',best,flush=True)


def evaluate(out,n=500):
    out=Path(out);torch.set_num_threads(1)
    ck=torch.load(out/'encoder.pt',weights_only=False)
    model=DirectEncoder();model.load_state_dict(ck['model']);model.eval()
    y,truth,_,_=E.make_data(n,TEST_SEED)
    torch.manual_seed(99)
    start=time.perf_counter();pd=posterior_samples(model,y);seconds=time.perf_counter()-start
    stats=E.metrics(pd,truth.numpy())
    # Numerical reference is evaluation only, after checkpoint selection and predictions.
    ref=numerical_targets(y,size=501,span=5.)
    fine=numerical_targets(y,size=751,span=6.,return_marginals=True)
    mu,L=model(y)
    KL=forward_kl(mu,L,fine['mu'],fine['cov']).detach()
    psd=(L@L.transpose(1,2)).diagonal(dim1=1,dim2=2).sqrt().detach()
    gsd=fine['cov'].diagonal(dim1=1,dim2=2).sqrt()
    # Exact lognormal marginal mean and sd from encoder.
    scales=torch.tensor([H.LOG_BETA_S,H.LOG_ALPHA_S]);centers=torch.tensor([H.LOG_BETA_M,H.LOG_ALPHA_M])
    qmean=torch.exp(centers+scales*mu+.5*(scales*psd)**2).detach()
    qsd=qmean*torch.sqrt(torch.expm1((scales*psd)**2))
    gmean=fine['physical_moments'][:,:2]
    gsd_phys=(fine['physical_moments'][:,3:5]-gmean.square()).clamp(min=0).sqrt()
    reference={}
    for j,name in enumerate(['beta','alpha']):
        gm=gmean[:,j].numpy();tt=truth[:,j].numpy()
        reference[name]={'corr':float(np.corrcoef(gm,tt)[0,1]),'rmse':float(np.sqrt(np.mean((gm-tt)**2))),
                         'encoder_mean_rmse_vs_grid':float((qmean[:,j]-gmean[:,j]).square().mean().sqrt()),
                         'mean_encoder_sd':float(qsd[:,j].mean()),'mean_grid_sd':float(gsd_phys[:,j].mean())}
    # Compare Gaussian CDF to numerical marginal CDF at grid-bin boundaries.
    endpoints=fine['axis']+.5*(fine['axis'][1]-fine['axis'][0])
    qcdf=torch.distributions.Normal(mu.detach()[:,:,None],psd[:,:,None]).cdf(endpoints)
    ks=(qcdf-fine['marginal_cdf']).abs().max(2).values
    result={'marginal_cdf_max_error_mean':ks.mean(0).tolist(),
            'marginal_cdf_max_error_p90':torch.quantile(ks,.9,dim=0).tolist(),
            'checkpoint':{k:v for k,v in ck.items() if k!='model'},'test_seed':TEST_SEED,'n_test':n,
            'test_inference':'one encoder call; no optimizer, decoder, grid or true labels used to produce predictions',
            'metrics':stats,'reference':reference,'mean_moment_KL':float(KL.mean()),
            'standardized_sd_ratio_mean':(psd/gsd).mean(0).tolist(),
            'grid_check':{'coarse':[501,5.],'fine':[751,6.],
                          'max_mu_change':float((ref['mu']-fine['mu']).abs().max()),
                          'max_cov_change':float((ref['cov']-fine['cov']).abs().max()),
                          'max_boundary_mass':float(fine['edge_mass'].max())},
            'inference_seconds_including_4000_draws':seconds}
    np.savez(out/'test_predictions.npz',draws=pd,truth=truth.numpy(),y=y.numpy(),grid_mean=gmean.numpy(),
             encoder_mean=qmean.numpy(),grid_sd=gsd_phys.numpy(),encoder_sd=qsd.numpy())
    (out/'evaluation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['train','evaluate'])
    ap.add_argument('--out',default='results_encoder/direct');ap.add_argument('--n_train',type=int,default=12000)
    ap.add_argument('--epochs',type=int,default=160);a=ap.parse_args()
    if a.mode=='train':train(a.out,a.n_train,a.epochs)
    else:evaluate(a.out)
