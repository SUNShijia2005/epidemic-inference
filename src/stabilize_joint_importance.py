"""Counts-only adaptive sample-budget diagnostic on previously tested flagged cases."""
import json,time
from pathlib import Path
import numpy as np,torch
import brownian_joint_conditional as C
from diagnose_joint_importance import infer,SOURCE,ROOT
from evaluate_brownian_joint_upgrade import metrics
OUT=ROOT/'adaptive';OUT.mkdir(exist_ok=False);torch.set_num_threads(1)
old=np.load(ROOT/'fresh_outputs.npz');indices=np.flatnonzero(old['reliability_flag']);y=C.J.simulate(512,1041001)['y']
m=C.Model().double();m.load_state_dict(torch.load(SOURCE,weights_only=False)['model']);m.eval()
protocol={'cases':'all46 previously flagged cases among the same512; this is follow-up diagnosis, not new held-out confirmation','budgets':[16384,65536],'stop':'ESS>=100 and max normalized weight<=0.1','decision_information':'observed counts and sample weights only; no target truths','independent_repeat':'8192 draws for initially flagged cases that pass, to detect center instability','production_change':False};(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
p={k:old[k].copy() for k in old.files if k not in ['ess','max_weight','reliability_flag']};ess=old['ess'].copy();mw=old['max_weight'].copy();records=[];start=time.time()
for n,i in enumerate(indices):
 for draws in [16384,65536]:
  q,d=infer(m,y[i:i+1],draws,1050000+int(i)+draws,True)
  if d['ess'][0]>=100 and d['max_weight'][0]<=.1:break
 for k in p:p[k][i]=q[k][0]
 ess[i]=d['ess'][0];mw[i]=d['max_weight'][0];row={'case':int(i),'draws':draws,'ess':float(ess[i]),'max_weight':float(mw[i]),'weight_passed':bool(ess[i]>=100 and mw[i]<=.1)}
 # Repeat only as a check, never select a result by truth or agreement.
 q2,d2=infer(m,y[i:i+1],8192,1060000+int(i),True)
 width=q['alpha_hi90'][0]-q['alpha_lo90'][0]
 row['alpha_repeat_center_difference_over_interval_width']=float(abs(q['alpha_mean'][0]-q2['alpha_mean'][0])/width)
 row['repeat_ess']=float(d2['ess'][0]);row['repeat_max_weight']=float(d2['max_weight'][0])
 row['repeat_check_passed']=bool(d2['ess'][0]>=100 and d2['max_weight'][0]<=.1 and row['alpha_repeat_center_difference_over_interval_width']<=.1)
 records.append(row)
 if (n+1)%10==0:print('cases',n+1,'seconds',time.time()-start,flush=True)
 (OUT/'progress.json').write_text(json.dumps(records,indent=2))
flags=(ess<100)|(mw>.1);repeat_flags=np.zeros(512,dtype=bool)
for row in records:repeat_flags[row['case']]=not row['repeat_check_passed']
np.savez_compressed(OUT/'outputs.npz',**p,ess=ess,max_weight=mw,reliability_flag=flags,repeat_flag=repeat_flags)
# Target truths are opened only after all budget decisions and outputs are frozen.
data=C.J.simulate(512,1041001);boot=np.random.default_rng(1043000).integers(0,512,(1000,512));result={'previous_weight_flags':len(indices),'remaining_weight_flags':int(flags.sum()),'additional_or_remaining_repeat_flags':int(repeat_flags.sum()),'union_flags':int((flags|repeat_flags).sum()),'seconds':time.time()-start,'metrics':metrics(data,{k:torch.from_numpy(v) for k,v in p.items()},boot),'records':records,'scope':'same512 test cases reused for adaptive diagnostic; weight thresholds and repeats are not proof of convergence'}
(OUT/'results.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='records'},flush=True)
