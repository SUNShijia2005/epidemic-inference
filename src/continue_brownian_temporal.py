"""Three stochastic continuation seeds; same architecture and one-pass inference."""
import argparse,json,time
from pathlib import Path
import torch
import brownian_beta_vae as B
import brownian_temporal_vae as T
from brownian_fast_elbo import objective
OUT=Path('results_brownian/temporal_repeat')
SEEDS=[151,157,163]
EPOCHS=60
INITIAL='results_brownian/temporal/temporal/model.pt'

@torch.no_grad()
def validation(m,y):
    with torch.random.fork_rng():
        torch.manual_seed(149002)
        return sum(objective(m,b,32).item()*len(b) for b in y.split(32))/len(y)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,choices=SEEDS,required=True);a=ap.parse_args()
    out=OUT/f'seed{a.seed}'
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);torch.set_num_threads(1);torch.manual_seed(a.seed)
    initial=torch.load(INITIAL,weights_only=False);model=T.Model();model.load_state_dict(initial['model']);model.eval()
    val=B.simulate(1024,149001)['y'];best=validation(model,val);baseline=best
    protocol={'architecture':'unchanged temporal encoder','initial_checkpoint':INITIAL,'initial_epoch':initial['epoch'],
        'seed':a.seed,'epochs':EPOCHS,'curves_per_epoch':2048,'train_seed_range':[150000+1000*a.seed,150000+1000*a.seed+EPOCHS-1],
        'validation_seed':149001,'validation_size':1024,'draws':16,'batch':64,'lr':.0001,
        'objective':'ordinary observation ELBO only','beta_labels':False,'MCMC_teacher':False,'calibration':False,
        'selection':'minimum validation negative ELBO including the unmodified initial model',
        'scope':'randomness in data, permutations and MC continuation; same warm-start weights, not independent initializations'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    def save(ep):torch.save({'model':model.state_dict(),'architecture':'temporal','epoch':ep,'validation':best,'protocol':protocol},out/'model.pt')
    save(0);params=list(model.temporal.parameters());opt=torch.optim.Adam(params,lr=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00001)
    torch.manual_seed(a.seed+1);start=time.time();history=[]
    for ep in range(EPOCHS):
        model.train();y=B.simulate(2048,150000+1000*a.seed+ep)['y'];total=0
        for ix in torch.randperm(len(y)).split(64):
            loss=objective(model,y[ix],16)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite ELBO')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,10);opt.step();total+=loss.item()*len(ix)
        scheduler.step()
        if ep%10==0 or ep==EPOCHS-1:
            model.eval();score=validation(model,val)
            if score<best:best=score;save(ep+1)
            row={'seed':a.seed,'epoch':ep+1,'train_negative_elbo':total/len(y),'validation_negative_elbo':score,
                'initial_validation':baseline,'seconds':time.time()-start}
            history.append(row);(out/'history.json').write_text(json.dumps(history,indent=2));print(row,flush=True)
    (out/'complete.json').write_text(json.dumps({'best_validation':best,'initial_validation':baseline,'seconds':time.time()-start}))

if __name__=='__main__':main()
