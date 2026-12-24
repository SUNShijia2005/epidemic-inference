"""Compare existing discrete decoder against continuous, daily piecewise-beta SIR."""
import json
from pathlib import Path
import numpy as np
import torch
from scipy.integrate import solve_ivp
import brownian_joint_vae as J
from audit_sir_20261012 import independent_mean
OUT=Path('results_brownian/audit_20261012')

def main():
    torch.set_num_threads(1);torch.manual_seed(519)
    w=torch.randn(16,121,dtype=torch.float64)
    beta=J.B.log_path(w[:,:120]).exp().numpy();alpha=(J.ALPHA_M+J.ALPHA_S*w[:,120]).exp().numpy()
    state=np.concatenate([np.full(16,99980.),np.full(16,20.)]);means=[]
    for day in range(120):
        def rhs(_,v):
            S=v[:16];I=v[16:];inc=beta[:,day]*S*I/100000
            return np.concatenate([-inc,inc-alpha*I])
        sol=solve_ivp(rhs,(0,1),state,method='DOP853',rtol=1e-10,atol=1e-9)
        assert sol.success
        new=sol.y[:,-1];means.append(np.maximum(.1*(state[:16]-new[:16]),1e-6));state=new
    ref=np.stack(means,1);rows={};arrays={'reference':ref,'beta':beta,'alpha':alpha}
    for steps in [2,4,8,16,32,64]:
        val=independent_mean(beta,alpha,steps);arrays[f'euler{steps}']=val
        relative=np.abs(val-ref).sum(1)/ref.sum(1)
        rows[str(steps)]={'mean_relative_L1':float(relative.mean()),'max_relative_L1':float(relative.max())}
    (OUT/'integration.json').write_text(json.dumps({'reference':'DOP853 rtol=1e-10 atol=1e-9, beta fixed within each day','cases':16,'fixed_prior_seed':519,'euler_substeps':rows,'note':'Numerical approximation error vs continuous SIR. Training/test previously use same 2-step discrete simulator, so this does not establish the cause of their undercoverage.'},indent=2))
    np.savez_compressed(OUT/'integration_curves.npz',**arrays)
    print(rows,flush=True)

if __name__=='__main__':main()
