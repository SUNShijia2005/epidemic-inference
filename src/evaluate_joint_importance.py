"""Fresh paired pilot, protocol fixed before truth-based metrics."""
import json,time
import numpy as np,torch
import brownian_joint_conditional as C
from diagnose_joint_importance import infer,SOURCE,ROOT
from evaluate_brownian_joint_upgrade import metrics
torch.set_num_threads(1)
protocol={'test_seed':1041001,'test_size':512,'draws':4096,'proposal':'50:50 frozen VAE and alpha-base-SD expanded1.5; weights use full mixture density','reliability_flag':'ESS<100 or maximum normalized weight>0.1; no cases excluded','truth_usage':'evaluation only; no selection, calibration or weights','production_change':'none; method adds sampling and SIR likelihood evaluations'}
(ROOT/'fresh_protocol.json').write_text(json.dumps(protocol,indent=2))
data=C.J.simulate(512,1041001);m=C.Model();m.load_state_dict(torch.load(SOURCE,weights_only=False)['model']);m.eval();base=C.predict(m,data['y']);m=m.double();parts=[];quality=[];start=time.time()
for i,y in enumerate(data['y'].split(16)):
 p,d=infer(m,y,4096,1042000+i,True);parts.append(p);quality.append(d)
 if (i+1)%8==0:print('cases',16*(i+1),'seconds',time.time()-start,flush=True)
p={k:torch.from_numpy(np.concatenate([r[k] for r in parts])) for k in parts[0]};ess=np.concatenate([d['ess'] for d in quality]);mw=np.concatenate([d['max_weight'] for d in quality]);flag=(ess<100)|(mw>.1)
boot=np.random.default_rng(1043000).integers(0,512,(1000,512));result={'vae':metrics(data,base,boot),'joint_weighted':metrics(data,p,boot),'quality':{'ess_min':float(ess.min()),'ess_median':float(np.median(ess)),'max_single_weight':float(mw.max()),'flagged_cases':int(flag.sum()),'flagged_case_indices':np.flatnonzero(flag).tolist()},'weighted_seconds':time.time()-start,'paired_coverage_change':{}}
for par in ['alpha','beta']:
 t=data[par];a=((t>=base[par+'_lo90'])&(t<=base[par+'_hi90'])).float().reshape(512,-1).mean(1).numpy();b=((t>=p[par+'_lo90'])&(t<=p[par+'_hi90'])).float().reshape(512,-1).mean(1).numpy();d=b-a
 result['paired_coverage_change'][par]={'change':float(d.mean()),'bootstrap95_ci':np.quantile(d[boot].mean(1),[.025,.975]).tolist()}
np.savez_compressed(ROOT/'fresh_outputs.npz',**{k:v.numpy() for k,v in p.items()},ess=ess,max_weight=mw,reliability_flag=flag)
(ROOT/'fresh_metrics.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
