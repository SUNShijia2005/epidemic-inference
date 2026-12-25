"""Train the counts-only VAE on the accurate-integrator model (joint_rk4.py).

  scratch : random initialisation -> ELBO phase -> wake phase. One script, one seed.
  warm    : start from the existing default wake checkpoint, same recipe as train_joint_iwae.py.
Architecture, priors and posterior family are unchanged. Inputs are simulated counts only:
no parameter labels, no HMC teacher, no calibration. Checkpoints are chosen by a
counts-only importance-weighted bound on a fixed validation set. Test data are never opened here.
"""
import argparse, hashlib, json, math, time
from pathlib import Path
import torch
import joint_rk4 as R
import brownian_joint_attention as A
import brownian_joint_conditional as C
import brownian_joint_iwae as I
C.Likelihood = R.Likelihood                       # both objectives look the likelihood up here
ROOT = Path('results_brownian/rk4_vae_20261224'); VAL_SEED, VAL_N, WARM = 1590001, 512, Path('results_brownian/joint_iwae_20261013/wake/model.pt')


def train(m, phases, seed, out, protocol):
    out.mkdir(parents=True, exist_ok=False); (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    yv = R.simulate(VAL_N, VAL_SEED)['y']; hist, start, epoch0 = [], time.time(), 0
    best, _ = I.validation(m, yv, 128); hist.append({'phase': 'init', 'epoch': 0, 'validation': best}); print(hist[-1], flush=True)
    def save(tag, v): torch.save({'model': m.state_dict(), 'architecture': 'joint_alpha_attention', 'generative_model': 'joint_rk4', 'at': tag, 'validation': v, 'protocol': protocol}, out / 'model.pt')
    save('init', best)
    for ph in phases:
        base = [p for n, p in m.named_parameters() if n.startswith('base.')]; head = [p for n, p in m.named_parameters() if not n.startswith('base.')]
        opt = torch.optim.Adam([{'params': head, 'lr': ph['lr']}, {'params': base, 'lr': ph['lr'] * ph['base_factor']}])
        steps = ph['epochs'] * 16; warm = ph.get('warmup', 0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / max(1, warm)) * (ph['floor'] + (1 - ph['floor']) * .5 * (1 + math.cos(math.pi * min(1, k / steps)))))
        obj = {'elbo': C.objective, 'wake': I.wake_objective}[ph['objective']]
        for e in range(ph['epochs']):
            y = R.simulate(1024, 20_000_000 + seed * 100_000 + epoch0)['y']; torch.manual_seed(30_000_000 + seed * 100_000 + epoch0); epoch0 += 1; tot = 0
            for ix in torch.randperm(1024).split(64):
                opt.zero_grad(); loss = obj(m, y[ix], ph['draws'])
                if not torch.isfinite(loss): raise RuntimeError(f'nonfinite loss at epoch {epoch0}')
                loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10, error_if_nonfinite=True); opt.step(); sched.step(); tot += loss.item() / 16
            if (e + 1) % ph['validate_every'] == 0 or e + 1 == ph['epochs']:
                v, ess = I.validation(m, yv, 128); hist.append({'phase': ph['objective'], 'epoch': epoch0, 'train': tot, 'validation': v, 'median_ess': ess.median().item(), 'seconds': round(time.time() - start)}); print(hist[-1], flush=True)
                if v < best: best = v; save(f"{ph['objective']}@{epoch0}", v)
                (out / 'history.json').write_text(json.dumps(hist, indent=1))
    (out / 'complete.json').write_text(json.dumps({'best': best, 'seconds': time.time() - start, 'sha256': hashlib.sha256((out / 'model.pt').read_bytes()).hexdigest()}, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['scratch', 'warm']); ap.add_argument('--seed', type=int, required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--elbo-epochs', type=int, default=400); ap.add_argument('--wake-epochs', type=int, default=100); ap.add_argument('--lr', type=float, default=1e-3); a = ap.parse_args()
    torch.set_num_threads(1); torch.manual_seed(a.seed); m = A.Model()
    if a.mode == 'warm':
        m.load_state_dict(torch.load(WARM, weights_only=False)['model'])
        phases = [{'objective': 'wake', 'epochs': 80, 'draws': 64, 'lr': 1e-4, 'base_factor': .2, 'floor': .02, 'validate_every': 10}]
    else:
        m.base.base.fit_scaler(R.simulate(4096, 20_000_000 + a.seed * 100_000 + 99_999)['y'])
        phases = [{'objective': 'elbo', 'epochs': a.elbo_epochs, 'draws': 16, 'lr': a.lr, 'base_factor': 1., 'floor': .02, 'warmup': 200, 'validate_every': 20},
                  {'objective': 'wake', 'epochs': a.wake_epochs, 'draws': 64, 'lr': 2e-4, 'base_factor': 1., 'floor': .02, 'validate_every': 10}]
    train(m, phases, a.seed, ROOT / a.out, {'mode': a.mode, 'seed': a.seed, 'phases': phases, 'cases_per_epoch': 1024, 'batch': 64, 'validation': {'seed': VAL_SEED, 'n': VAL_N, 'draws': 128}, 'selection': 'minimum counts-only validation bound', 'labels': False, 'teacher': False, 'calibration': False,
          **({'source': str(WARM), 'source_sha256': hashlib.sha256(WARM.read_bytes()).hexdigest()} if a.mode == 'warm' else {})})
