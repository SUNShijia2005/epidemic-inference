"""Train the household VAE from random initialisation. One kind of data, one seed.
  stage 1  household_vae.py   reads the data once                                    ELBO
  stage 2  household_vae2.py  checks the answer at seven points and corrects it twice   ELBO, then the reweighted wake objective (stage 1 stays fixed)
Inputs are simulated counts and household surveys only: no parameter labels, no HMC teacher, no calibration. Checkpoints are chosen by an
importance-weighted bound on a fixed simulated validation set. Test data are never opened here."""
import argparse, hashlib, json, math, time
from pathlib import Path
import torch
import household_vae as V, household_vae2 as W
ROOT = V.M.ROOT / 'results_household/vae_20261226'; VAL_SEED, VAL_N, SIZE, BATCH = 1710001, 256, 1024, 64


class Trainer:
    def __init__(self, design, seed, out, protocol, simulate=V.simulate): self.design, self.seed, self.out, self.protocol, self.hist, self.start, self.epoch = design, seed, out, protocol, [], time.time(), 0; self.simulate = simulate; self.v = simulate(VAL_N, VAL_SEED, design)

    def validate(self, m, tag, train_loss, name):
        m.eval(); b = V.bound(m, self.v['y'], self.v['c']); m.train(); r = {'phase': tag, 'epoch': self.epoch, 'train': train_loss, 'bound': b[0].mean().item(), 'negative_elbo': b[1].mean().item(), 'median_ess_fraction': b[2].median().item(), 'seconds': round(time.time() - self.start)}; self.hist.append(r); print(json.dumps(r), flush=True); (self.out / 'history.json').write_text(json.dumps(self.hist, indent=1))
        if r['bound'] < self.best: self.best = r['bound']; torch.save({'model': m.state_dict(), 'design': self.design, 'at': f'{tag}@{self.epoch}', 'validation': self.best, 'protocol': self.protocol}, self.out / name)

    def run(self, m, ph, name):
        par = [p for p in m.parameters() if p.requires_grad]; opt = torch.optim.Adam(par, lr=ph['lr']); steps = ph['epochs'] * (SIZE // BATCH); f = {'elbo': V.elbo, 'elbo2': W.loss, 'wake2': W.wake_loss}[ph['objective']]
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / max(1, ph['warmup'])) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, k / steps)))))
        for e in range(ph['epochs']):
            s = self.simulate(SIZE, 40_000_000 + self.seed * 100_000 + self.epoch, self.design); torch.manual_seed(50_000_000 + self.seed * 100_000 + self.epoch); self.epoch += 1; tot = 0
            for ix in torch.randperm(SIZE).split(BATCH):
                opt.zero_grad(); loss = f(m, s['y'][ix], s['c'][ix], ph['draws'])
                if not torch.isfinite(loss): raise RuntimeError(f'nonfinite loss at epoch {self.epoch}')
                loss.backward(); torch.nn.utils.clip_grad_norm_(par, ph['clip'], error_if_nonfinite=True); opt.step(); sched.step(); tot += loss.item() * BATCH / SIZE
            if (e + 1) % ph['validate_every'] == 0 or e + 1 == ph['epochs']: self.validate(m, ph['objective'], tot, name)


def two_stages(m, design, seed, out, protocol, phases, simulate):
    t = Trainer(design, seed, out, protocol, simulate); q = simulate(4096, 40_000_000 + seed * 100_000 + 99_999, design); m.fit_scaler(q['y'], q['c']); t.best = math.inf; t.validate(m, 'init', None, 'stage1.pt'); t.run(m, phases[0], 'stage1.pt')
    m.load_state_dict(torch.load(out / 'stage1.pt', weights_only=False)['model']); w = W.Model(m); t.best = math.inf; t.run(w, phases[1], 'model.pt'); w.load_state_dict(torch.load(out / 'model.pt', weights_only=False)['model']); t.run(w, phases[2], 'model.pt'); return t


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('design', choices=list(V.DESIGNS)); ap.add_argument('--seed', type=int, required=True); ap.add_argument('--out', required=True); ap.add_argument('--root', default=str(ROOT)); ap.add_argument('--epochs', type=int, nargs=3, default=(120, 20, 10)); a = ap.parse_args(); torch.set_num_threads(2); torch.manual_seed(a.seed); out = Path(a.root) / a.out; out.mkdir(parents=True, exist_ok=False)
    phases = [{'objective': 'elbo', 'epochs': a.epochs[0], 'draws': 8, 'lr': 1e-3, 'warmup': 200, 'clip': 10, 'validate_every': 10}, {'objective': 'elbo2', 'epochs': a.epochs[1], 'draws': 8, 'lr': 2e-3, 'warmup': 50, 'clip': 5, 'validate_every': 5}, {'objective': 'wake2', 'epochs': a.epochs[2], 'draws': 64, 'lr': 5e-4, 'warmup': 1, 'clip': 5, 'validate_every': 5}]
    protocol = {'design': a.design, 'seed': a.seed, 'phases': phases, 'outbreaks_per_epoch': SIZE, 'batch': BATCH, 'validation': {'seed': VAL_SEED, 'n': VAL_N, 'draws': 128}, 'selection': 'smallest importance-weighted bound on simulated validation data, within each stage', 'labels': False, 'teacher': False, 'calibration': False}; (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    t = two_stages(V.Model(a.design), a.design, a.seed, out, protocol, phases, V.simulate)
    (out / 'complete.json').write_text(json.dumps({'best': t.best, 'seconds': time.time() - t.start, 'sha256': {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in ('stage1.pt', 'model.pt')}}, indent=2))
