"""Frozen diagnostic: independent decoder/gradient checks and simple SIR reference.
No training; no reference or truth is passed into any encoder.
"""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
from scipy.special import gammaln
import brownian_joint_vae as J
from brownian_joint_elbo import compiled
import experiment_alpha as E
import sir_hybrid_vae as H
from infer_elbo_only import load_model,predict
from diagnose_alpha_posterior import reference
OUT=Path('results_brownian/audit_20261012')

def independent_mean(beta,alpha,steps=2):
    S=np.full(len(alpha),99980.);I=np.full(len(alpha),20.);means=[]
    for t in range(120):
        acc=np.zeros(len(alpha))
        for _ in range(steps):
            inc=np.minimum(np.maximum(beta[:,t]*S*I/100000/steps,0),S)
            recovered=alpha*I/steps
            S=S-inc;I=np.maximum(I+inc-recovered,0);acc+=inc
        means.append(.1*acc)
    return np.maximum(np.stack(means,1),1e-6)

def main():
    torch.set_num_threads(1);torch.manual_seed(519)
    ck=Path('results_elbo/fresh_ablation/matched_fresh/model.pt')
    protocol={'constant_checkpoint':str(ck),'sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),'constant_sir_new_test_seed':519001,'n':512,'grid_size':501,'grid_span':6.,'grid_check_size':751,'grid_check_cases':'first32','reference_use':'evaluation only, same constant SIR model; not a reference for Brownian beta(t)','no_training_or_calibration':True}
    (OUT/'simple_protocol.json').write_text(json.dumps(protocol,indent=2))
    w=torch.randn(16,121,dtype=torch.float64)
    beta=J.B.log_path(w[:,:120]).exp().numpy();alpha=(J.ALPHA_M+J.ALPHA_S*w[:,120]).exp().numpy()
    independent=independent_mean(beta,alpha);decoder=J.observation_mean(w).numpy()
    diff=float(np.abs(independent-decoder).max());np.testing.assert_allclose(independent,decoder,rtol=2e-10,atol=1e-9)
    # Explicit NB log PMF and independently calculated incidence.
    y=J.simulate(16,519101)['y'].double().numpy();lp,grad=compiled(w.numpy(),y)
    ll=(gammaln(y+10)-gammaln(y+1)-gammaln(10)+10*np.log(10)+y*np.log(independent)-(y+10)*np.log(independent+10)).sum(1)
    np.testing.assert_allclose(lp,ll,rtol=1e-10,atol=1e-7)
    fd_errors=[]
    for coordinate in [0,1,30,60,119,120]:
        a=w.numpy().copy();b=a.copy();a[:,coordinate]+=1e-5;b[:,coordinate]-=1e-5
        fd=(compiled(a,y)[0]-compiled(b,y)[0])/(2e-5)
        fd_errors.append(float(np.max(np.abs(fd-grad[:,coordinate])/(1+np.abs(fd)))))
    assert max(fd_errors)<1e-5
    fine=independent_mean(beta,alpha,steps=16)
    relative=np.abs(independent-fine).sum(1)/fine.sum(1)
    audit={'independent_numpy_vs_torch_max_mean_abs_error':diff,'independent_NB_vs_compiled_max_loglik_abs_error':float(np.abs(lp-ll).max()),'finite_difference_max_scaled_gradient_error':max(fd_errors),'euler_2_vs_16_substeps_relative_L1_mean':float(relative.mean()),'euler_2_vs_16_substeps_relative_L1_max':float(relative.max()),'integration_note':'Discretization sensitivity, not a bug or explanation of same-discretization recovery tests.'}
    (OUT/'decoder_audit.json').write_text(json.dumps(audit,indent=2));print('DECODER',audit,flush=True)
    y,theta,_,_=E.make_data(512,519001)
    model=load_model(ck)
    assert model.nn_scale==0, 'Must use a constant-SIR model for a same-model reference'
    p=predict(model,y)
    print('Frozen pure-SIR encoder predictions complete. Building reference.',flush=True)
    ref=reference(y,size=501,span=6.)
    fine=reference(y[:32],size=751,span=6.)
    numerical={'max_boundary_mass':float(ref['edge'].max()),'max_mean_difference_501_751':float(np.max(np.abs(ref['mean'][:32]-fine['mean']))),'max_interval_endpoint_difference_501_751':float(max(np.abs(ref[k][:32]-fine[k]).max() for k in ['lo','hi']))}
    assert numerical['max_boundary_mass']<1e-4
    assert numerical['max_mean_difference_501_751']<1e-4
    a=theta[:,1].numpy()
    def stat(mean,lo,hi):
        covered=(a>=lo)&(a<=hi)
        boot=np.random.default_rng(519002).integers(0,len(a),(2000,len(a)))
        return {'rmse':float(np.sqrt(np.mean((a-mean)**2))),'correlation':float(np.corrcoef(a,mean)[0,1]),'coverage90':float(covered.mean()),'coverage95_bootstrap':np.quantile(covered[boot].mean(1),[.025,.975]).tolist(),'mean_interval_width':float((hi-lo).mean())}
    vae=stat(p['mean'][:,1],p['lo90'][:,1],p['hi90'][:,1]);grid=stat(ref['mean'],ref['lo'],ref['hi'])
    lm=H.LOG_ALPHA_M+H.LOG_ALPHA_S*p['latent_mean'][:,1]
    result={'vae':vae,'numerical_posterior':grid,'numerical_checks':numerical,'posterior_mean_error_in_reference_sd_rms':float(np.sqrt(np.mean(((p['mean'][:,1]-ref['mean'])/ref['sd'])**2))),'median_vae_to_reference_interval_width':float(np.median((p['hi90'][:,1]-p['lo90'][:,1])/(ref['hi']-ref['lo']))),'scope':'constant beta and alpha only, fixed rho/k; not comparable task difficulty with time-varying beta'}
    (OUT/'simple_sir.json').write_text(json.dumps(result,indent=2));print('SIMPLE_SIR',result,flush=True)
    np.savez_compressed(OUT/'simple_sir_data.npz',y=y.numpy(),truth=theta.numpy(),vae_mean=p['mean'],vae_lo=p['lo90'],vae_hi=p['hi90'],**{'reference_'+k:v for k,v in ref.items()})
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==protocol['sha256']

if __name__=='__main__':main()
