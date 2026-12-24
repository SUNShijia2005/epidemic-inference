"""Controlled fixed/fresh observation-only continuations; see preregistered protocol."""
import argparse,json,time
from pathlib import Path
import torch
import temperature_beta_vae as T
from train_temperature_beta import validation

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['fixed','fresh'],required=True);a=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(52111)
    model=T.load_model('results_temperature/seed11/model.pt')
    y,temp=T.observations(8000,41001);yv,tv=T.observations(800,41002)
    out=Path('results_temperature/improvement')/a.mode;out.mkdir(exist_ok=True)
    opt=torch.optim.Adam(model.parameters(),lr=.0002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,100,eta_min=.00001)
    best=validation(model,yv,tv);history=[];start=time.time()
    def save(ep,val):
        torch.save({'model':model.state_dict(),'selected_epoch':ep,'validation_elbo':val,'mode':a.mode,'objective':'ordinary observation ELBO; no labels','parent':'results_temperature/seed11/model.pt'},out/'model.pt')
    save(0,best)
    for ep in range(100):
        if a.mode=='fresh':y,temp=T.observations(8000,52000+ep)
        model.train();total=0.
        for ix in torch.randperm(len(y)).split(128):
            loss=T.elbo(model,y[ix],temp[ix],8)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();total+=loss.item()*len(ix)
        sched.step()
        if ep%10==9:
            val=validation(model,yv,tv)
            if val<best:best=val;save(ep+1,val)
            row={'epoch':ep+1,'train':total/len(y),'validation':val,'best':best,'seconds':time.time()-start};history.append(row)
            (out/'history.json').write_text(json.dumps(history,indent=2));print(a.mode,row,flush=True)
    print('COMPLETE: no test evaluated',flush=True)
if __name__=='__main__':main()
