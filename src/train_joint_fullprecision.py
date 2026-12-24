"""Paired counts-only training, with test seeds reserved before training."""
import argparse,json,hashlib,time
from pathlib import Path
import torch
import brownian_joint_conditional as J
import brownian_joint_fullprecision as C
from train_joint_end_to_end import enable_joint_training

@torch.no_grad()
def validation(m,backend,y):
    with torch.random.fork_rng():
        torch.manual_seed(1120002)
        return sum(backend.objective(m,b,64).item()*len(b) for b in y.split(32))/len(y)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['fullprecision','continued'],required=True);a=ap.parse_args()
    root=Path('results_brownian/joint_fullprecision_20261013');out=root/a.arm;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(1110)
    backend=C if a.arm=='fullprecision' else J;m=backend.Model();source=Path('results_brownian/joint_conditional_20261013/conditional/model.pt')
    missing,unexpected=m.load_state_dict(torch.load(source,weights_only=False)['model'],strict=False)
    assert not unexpected and all(k.startswith('precision_') for k in missing)
    enable_joint_training(m)
    protocol={'arm':a.arm,'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'epochs':100,'train_per_epoch':1024,'train_seeds':[1110000,1110099],'validation_seed':1120001,'validation_size':512,'reserved_test_seed':1130001,'reserved_test_size':2048,'draws':32,'selection':'minimum validation counts ELBO including epoch zero; then common 256-draw validation comparison before test generation','input':'120 observed daily counts only','labels':False,'teacher':False,'calibration':False,'unchanged':'SIR decoder, generative priors, observation ELBO and 90% quantiles','architecture':'joint_alpha_fullprecision' if a.arm=='fullprecision' else 'joint_alpha_conditional','posterior_change':'full triangular precision correction enables additional joint alpha-beta covariance directions' if a.arm=='fullprecision' else 'none; matched training continuation'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    yv=J.J.simulate(512,1120001)['y'];best=validation(m,backend,yv);history=[]
    def save(epoch,value):torch.save({'model':m.state_dict(),'architecture':protocol['architecture'],'epoch':epoch,'validation':value,'protocol':protocol},out/'model.pt')
    save(0,best);print('initial',best,flush=True)
    groups=[{'params':[p for n,p in m.named_parameters() if not n.startswith(('base.','precision_head.'))],'lr':1e-4},{'params':list(m.base.parameters()),'lr':2e-5}]
    if a.arm=='fullprecision':groups.append({'params':list(m.precision_head.parameters()),'lr':2e-4})
    opt=torch.optim.Adam(groups);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,100,eta_min=2e-6);start=time.time()
    for epoch in range(100):
        m.train();y=J.J.simulate(1024,1110000+epoch)['y'];total=0
        for ix in torch.randperm(len(y)).split(64):
            loss=backend.objective(m,y[ix],32)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite ELBO')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10);opt.step();total+=loss.item()*len(ix)
        sched.step()
        if (epoch+1)%5==0:
            m.eval();v=validation(m,backend,yv);row={'epoch':epoch+1,'train':total/len(y),'validation':v,'seconds':time.time()-start};history.append(row);print(row,flush=True)
            if v<best:best=v;save(epoch+1,v)
            (out/'history.json').write_text(json.dumps(history,indent=2))
    ck=torch.load(out/'model.pt',weights_only=False);(out/'selection.json').write_text(json.dumps({'epoch':ck['epoch'],'validation':ck['validation'],'checkpoint_sha256':hashlib.sha256((out/'model.pt').read_bytes()).hexdigest(),'test_generated':False},indent=2))
if __name__=='__main__':main()
