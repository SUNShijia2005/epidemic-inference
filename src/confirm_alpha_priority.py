"""Prospective follow-up of an exploratory alpha signal, frozen weights."""
import json,hashlib
from pathlib import Path
import numpy as np,torch
import brownian_joint_attention as A
import brownian_joint_conditional as C
from train_alpha_priority import ROOT,SOURCE
from evaluate_brownian_joint_upgrade import metrics
@torch.no_grad()
def main():
 torch.set_num_threads(1);out=ROOT/'confirmation';out.mkdir(exist_ok=False)
 paths={'current':SOURCE,'priority':ROOT/'priority/model.pt'}
 protocol={'reason':'Exploratory prior test showed alpha improvement in priority arm, although the original validation winner was ordinary and the first-stage deployment gate failed. Original first-stage results and decision remain unchanged. This new confirmation is explicitly post-exploration, not the original untouched test.','weights_frozen':{n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in paths.items()},'test_seed':1540001,'test_size':4096,'no_training':True,'no_other_candidates':True,'test_generated':False,'gate':'promote only if alpha RMSE paired95 upper bound < 0, beta RMSE paired95 upper bound < 0.002*current beta RMSE, both interval scores no worse, neither coverage drops >0.01'}
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));data=C.J.simulate(4096,1540001);boot=np.random.default_rng(1540002).integers(0,4096,(1000,4096));results={};predictions={}
 for name,path in paths.items():
  m=A.Model();m.load_state_dict(torch.load(path,weights_only=False)['model']);m.eval();p=C.predict(m,data['y']);predictions[name]=p;results[name]=metrics(data,p,boot)
  results[name]['alpha']['regression_slope']=float(np.polyfit(data['alpha'].numpy(),p['alpha_mean'].numpy(),1)[0])
  print(name,results[name],flush=True);np.savez_compressed(out/(name+'_predictions.npz'),**{k:v.numpy() for k,v in p.items()})
 paired={}
 for par in ['alpha','beta']:
  errs=[(predictions[n][par+'_mean']-data[par]).square().reshape(4096,-1).mean(1).numpy() for n in ['priority','current']]
  delta=np.sqrt(errs[0][boot].mean(1))-np.sqrt(errs[1][boot].mean(1));paired[par]={'rmse_delta':results['priority'][par]['rmse']-results['current'][par]['rmse'],'paired95_ci':np.quantile(delta,[.025,.975]).tolist()}
 promote=paired['alpha']['paired95_ci'][1]<0 and paired['beta']['paired95_ci'][1]<.002*results['current']['beta']['rmse'] and all(results['priority'][p]['interval_score90']<=results['current'][p]['interval_score90'] and results['priority'][p]['coverage90']>=results['current'][p]['coverage90']-.01 for p in ['alpha','beta'])
 (out/'metrics.json').write_text(json.dumps(results,indent=2));(out/'paired_comparisons.json').write_text(json.dumps(paired,indent=2));(out/'decision.json').write_text(json.dumps({'promote':bool(promote),'paired':paired},indent=2));np.savez_compressed(out/'test_data.npz',**{k:v.numpy() for k,v in data.items()});(out/'evaluation_record.json').write_text(json.dumps({**protocol,'test_generated':True},indent=2));print('promote',promote,'paired',paired,flush=True)
 rows=[]
 for n,r in results.items():
  rows.append(f'|{n}|{r["alpha"]["rmse"]:.6f}|{r["alpha"]["correlation"]:.3f}|{r["alpha"]["coverage90"]:.2%}|{r["beta"]["rmse"]:.6f}|{r["beta"]["coverage90"]:.2%}|')
 (out/'REPORT.md').write_text('# Independent confirmation of exploratory alpha improvement\n\nThe alpha-priority candidate was identified from the preceding exploratory test; it did not win the original validation criterion. No first-stage deployment occurred. Both weights were then frozen, this follow-up protocol recorded, and 4096 fresh cases generated (seed1540001). No further training or candidate search. All alpha/beta priors and observation conditions remain unchanged. This is one additional test batch, not replication across training seeds.\n\n|Model|Alpha RMSE|Alpha r|Alpha coverage90|Beta RMSE|Beta coverage90|\n|---|---:|---:|---:|---:|---:|\n'+'\n'.join(rows)+f'\n\nPredeclared confirmation deployment gate passed: {promote}. Paired intervals: {paired}.\n')
if __name__=='__main__':main()
