"""Counts-only paired continuation; freeze selection before generating test data."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
import brownian_joint_curved as J

def enable_joint_training(model):
    model.joint_training=True
    model.base.joint_training=True
    for p in model.parameters():p.requires_grad_(True)

@torch.no_grad()
def validate(model,y):
    with torch.random.fork_rng():
        torch.manual_seed(620002)
        return sum(J.objective(model,b,64).item()*len(b) for b in y.split(32))/len(y)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['joint','heads'],required=True);a=ap.parse_args()
    out=Path('results_brownian/joint_end_to_end_20261012')/a.arm;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(610)
    source=Path('results_brownian/joint_alpha_curved/model.pt');m=J.Model();m.load_state_dict(torch.load(source,weights_only=False)['model'])
    if a.arm=='joint':enable_joint_training(m)
    protocol={'arm':a.arm,'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'epochs':80,'train_per_epoch':1024,'train_seeds':[610000,610079],'validation_seed':620001,'validation_size':512,'reserved_test_seed':630001,'reserved_test_size':2048,'draws':32,'selection':'minimum counts-only validation negative ELBO, includes unchanged epoch 0','input':'120 observed counts only','objective':'unchanged ordinary ELBO, same priors and decoder','labels':False,'teacher':False,'calibration':False,'local_optimization_at_prediction':False,'learning_rate_existing_heads':.0001,'learning_rate_unfrozen_base':.00002}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    yv=J.simulate(512,620001)['y'];best=validate(m,yv);history=[];start=time.time()
    def save(epoch,v):torch.save({'model':m.state_dict(),'architecture':'joint_alpha_curved','epoch':epoch,'validation':v,'protocol':protocol},out/'model.pt')
    save(0,best);print('initial',best,flush=True)
    groups=[{'params':[p for n,p in m.named_parameters() if p.requires_grad and not n.startswith('base.')],'lr':1e-4}]
    if a.arm=='joint':groups.append({'params':list(m.base.parameters()),'lr':2e-5})
    opt=torch.optim.Adam(groups);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,80,eta_min=2e-6)
    for epoch in range(80):
        m.train();y=J.simulate(1024,610000+epoch)['y'];total=0
        for ix in torch.randperm(len(y)).split(64):
            loss=J.objective(m,y[ix],32)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite objective')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),10);opt.step();total+=loss.item()*len(ix)
        sched.step()
        if (epoch+1)%5==0:
            m.eval();v=validate(m,yv);row={'epoch':epoch+1,'train':total/len(y),'validation':v,'seconds':time.time()-start};history.append(row);print(row,flush=True)
            if v<best:best=v;save(epoch+1,v)
            (out/'history.json').write_text(json.dumps(history,indent=2))
    ck=torch.load(out/'model.pt',weights_only=False);(out/'selection.json').write_text(json.dumps({'epoch':ck['epoch'],'validation':ck['validation'],'checkpoint_sha256':hashlib.sha256((out/'model.pt').read_bytes()).hexdigest(),'test_generated':False},indent=2))
if __name__=='__main__':main()
