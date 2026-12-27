"""Train the two-stage VAE for the original counts-only model (counts_vae.py). Same recipe and same script pieces as the household network; simulated counts only, no labels."""
import argparse, hashlib, json, time
from pathlib import Path
import torch
import counts_vae as C, train_household_vae as T
ROOT = C.R.ROOT / 'results_brownian/two_stage_vae_20261226'

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, required=True); ap.add_argument('--out', required=True); ap.add_argument('--root', default=str(ROOT)); ap.add_argument('--epochs', type=int, nargs=3, default=(120, 20, 10)); ap.add_argument('--threads', type=int, default=2); a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); out = Path(a.root) / a.out; out.mkdir(parents=True, exist_ok=False)
    phases = [{'objective': 'elbo', 'epochs': a.epochs[0], 'draws': 8, 'lr': 1e-3, 'warmup': 200, 'clip': 10, 'validate_every': 10}, {'objective': 'elbo2', 'epochs': a.epochs[1], 'draws': 8, 'lr': 2e-3, 'warmup': 50, 'clip': 5, 'validate_every': 5}, {'objective': 'wake2', 'epochs': a.epochs[2], 'draws': 64, 'lr': 5e-4, 'warmup': 1, 'clip': 5, 'validate_every': 5}]
    protocol = {'model': 'joint_rk4 (counts only, no households)', 'seed': a.seed, 'phases': phases, 'outbreaks_per_epoch': T.SIZE, 'batch': T.BATCH, 'validation': {'seed': T.VAL_SEED, 'n': T.VAL_N, 'draws': 128}, 'labels': False, 'teacher': False, 'calibration': False}; (out / 'protocol.json').write_text(json.dumps(protocol, indent=2)); t = T.two_stages(C.Model(), 'A', a.seed, out, protocol, phases, C.simulate)
    (out / 'complete.json').write_text(json.dumps({'best': t.best, 'seconds': time.time() - t.start, 'sha256': {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in ('stage1.pt', 'model.pt')}}, indent=2))
