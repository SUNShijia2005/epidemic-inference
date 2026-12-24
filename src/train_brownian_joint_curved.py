"""Train with counts only; select by held-out counts ELBO; never open test files."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
import brownian_joint_curved as J
import brownian_joint_coupled as C
from brownian_joint_curved import objective

@torch.no_grad()
def validation(model,y,mc_seed=210002):
    model.eval()
    with torch.random.fork_rng():
        torch.manual_seed(mc_seed)
        return sum(objective(model,b,64).item()*len(b) for b in y.split(32))/len(y)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=160)
    ap.add_argument('--seed',type=int,default=194)
    ap.add_argument('--train-start',type=int,default=200000)
    ap.add_argument('--validation-seed',type=int,default=210001)
    ap.add_argument('--validation-mc-seed',type=int,default=210002)
    ap.add_argument('--test-seed',type=int,default=220001)
    ap.add_argument('--out',default='results_brownian/joint_alpha_curved')
    a=ap.parse_args()
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    source=Path('results_brownian/joint_alpha_coupled/model.pt')
    ck=torch.load(source,weights_only=False)
    model=J.Model();model.load_state_dict(ck['model'],strict=False)
    protocol={'architecture':'joint_alpha_curved','epochs':a.epochs,'train_per_epoch':2048,
        'model_seed':a.seed,'train_seed_start':a.train_start,'train_seed_end':a.train_start+a.epochs-1,
        'validation_seed':a.validation_seed,'validation_size':512,'validation_mc_seed':a.validation_mc_seed,
        'reserved_test_seed':a.test_seed,'reserved_test_size':2048,
        'objective':'ordinary observation ELBO, exact unit-Jacobian quadratic-flow KL, 16 antithetic likelihood samples',
        'selection':'minimum validation negative ELBO; no truth or coverage used',
        'input':'120 observed case counts only; full-series smoothing',
        'unknowns':['Brownian beta(t)','one constant alpha per epidemic'],
        'fixed':{'rho':.1,'k':10,'population':100000,'I0':20,'sigma_beta':.05},
        'alpha_prior':'log(alpha) ~ N(log(0.2), 0.2^2)',
        'posterior':'quadratic alpha-to-beta flow of joint Gaussian; learned precision and linear/quadratic coupling',
        'true_parameter_labels':False,'calibration':False,'posterior_teacher':False,
        'inference':'single encoder forward, no optimization',
        'warm_start':str(source),'warm_start_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    # Discard simulation latent values immediately: the optimizer receives counts only.
    yv=J.simulate(512,a.validation_seed)['y']
    best=validation(model,yv,a.validation_mc_seed);history=[{'epoch':0,'validation_negative_elbo':best}]
    print(history[-1],flush=True)
    torch.save({'model':model.state_dict(),'architecture':'joint_alpha_curved','epoch':0,'validation':best,'protocol':protocol},out/'model.pt')
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.Adam(params,lr=2e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=1e-5)
    start=time.time()
    for epoch in range(a.epochs):
        model.train();y=J.simulate(2048,a.train_start+epoch)['y'];total=0.
        for ix in torch.randperm(len(y)).split(64):
            loss=objective(model,y[ix],16)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,10);opt.step()
            total+=loss.item()*len(ix)
        sched.step()
        if (epoch+1)%10==0 or epoch==a.epochs-1:
            v=validation(model,yv,a.validation_mc_seed)
            row={'epoch':epoch+1,'train_negative_elbo':total/len(y),'validation_negative_elbo':v,'seconds':time.time()-start}
            print(row,flush=True);history.append(row)
            if v<best:
                best=v;torch.save({'model':model.state_dict(),'architecture':'joint_alpha_curved','epoch':epoch+1,'validation':v,'protocol':protocol},out/'model.pt')
            (out/'history.json').write_text(json.dumps(history,indent=2))
    torch.save({'model':model.state_dict(),'architecture':'joint_alpha_curved','epoch':a.epochs,'protocol':protocol},out/'last.pt')
    ck=torch.load(out/'model.pt',weights_only=False)
    (out/'selection.json').write_text(json.dumps({'epoch':ck['epoch'],'validation':ck['validation'],'test_generated':False,'checkpoint_sha256':hashlib.sha256((out/'model.pt').read_bytes()).hexdigest()},indent=2))

if __name__=='__main__':main()
