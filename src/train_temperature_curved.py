import argparse,json,time
from pathlib import Path
import torch
import temperature_beta_vae as T
import temperature_curved_vae as C

@torch.no_grad()
def validation(m,y,t):
    m.eval()
    with torch.random.fork_rng():
        torch.manual_seed(42002)
        return sum(C.elbo(m,y[i:i+128],t[i:i+128],32).item()*len(y[i:i+128]) for i in range(0,len(y),128))/len(y)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['gaussian','curved'],required=True);a=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(60111)
    m=C.load_model('results_temperature/improvement/fresh/model.pt')
    if a.mode=='gaussian':
        for p in m.enc.curve_head.parameters():p.requires_grad_(False)
    yv,tv=T.observations(800,41002)
    out=Path('results_temperature/curved')/a.mode;out.mkdir(exist_ok=True)
    opt=torch.optim.Adam(m.parameters(),lr=.0002);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,100,eta_min=.00001)
    best=validation(m,yv,tv);hist=[];start=time.time()
    def save(ep):torch.save({'model':m.state_dict(),'mode':a.mode,'selected_epoch':ep,'validation_elbo':best,'objective':'ordinary ELBO, analytic unit-Jacobian KL; no labels'},out/'model.pt')
    save(0)
    for ep in range(100):
        y,t=T.observations(8000,60000+ep);m.train();total=0
        for ix in torch.randperm(len(y)).split(128):
            loss=C.elbo(m,y[ix],t[ix],8)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();total+=loss.item()*len(ix)
        sch.step()
        if ep%10==9:
            val=validation(m,yv,tv)
            if val<best:best=val;save(ep+1)
            row={'epoch':ep+1,'train':total/len(y),'validation':val,'best':best,'seconds':time.time()-start};hist.append(row)
            (out/'history.json').write_text(json.dumps(hist,indent=2));print(a.mode,row,flush=True)
    print('COMPLETE; no test evaluated',flush=True)
if __name__=='__main__':main()
