"""Fit temperature-conditioned posterior using observation ELBO only."""
import argparse,json,time
from pathlib import Path
import torch
from torch import nn
import temperature_beta_vae as T


@torch.no_grad()
def validation(model,y,temp):
    model.eval()
    with torch.random.fork_rng():
        torch.manual_seed(42002)
        return sum(T.elbo(model,y[i:i+128],temp[i:i+128],32).item()*len(y[i:i+128]) for i in range(0,len(y),128))/len(y)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=200)
    ap.add_argument('--seed',type=int,default=11);a=ap.parse_args();torch.set_num_threads(1)
    y,temp=T.observations(8000,41001);yv,tv=T.observations(800,41002)
    torch.manual_seed(a.seed);model=T.Model();model.enc.fit_scaler(y,temp)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=.00001)
    out=Path('results_temperature')/f'seed{a.seed}';out.mkdir(parents=True,exist_ok=True)
    best=float('inf');history=[];start=time.time()
    for ep in range(a.epochs):
        model.train();total=0.
        for ix in torch.randperm(len(y)).split(128):
            loss=T.elbo(model,y[ix],temp[ix],8)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite ELBO')
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            total+=loss.item()*len(ix)
        scheduler.step()
        if ep%10==0 or ep==a.epochs-1:
            val=validation(model,yv,tv)
            row={'epoch':ep+1,'train_elbo':total/len(y),'validation_elbo':val,'seconds':time.time()-start};history.append(row)
            if val<best:
                best=val
                torch.save({'model':model.state_dict(),'config':vars(a),'selected_epoch':ep+1,'validation_elbo':val,
                    'train_seed':41001,'validation_seed':41002,'unknowns':['beta0','alpha','kappa'],
                    'temperature_observed':True,'fixed_rho':.1,'fixed_k':10.,
                    'beta_law':'beta0 * exp(kappa * (temperature(t)-temperature(0))/10)',
                    'objective':'ordinary observation ELBO only; no parameter labels or posterior teacher'},out/'model.pt')
            (out/'history.json').write_text(json.dumps(history,indent=2));print(a.seed,row,flush=True)
    print('Training complete; no test data evaluated.',flush=True)


if __name__=='__main__':main()
