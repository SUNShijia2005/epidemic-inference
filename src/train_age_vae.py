"""Train the VAE for the two-age household model from random initialisation: one kind of data, one seed. Same objectives, phases and rules as train_household_vae.py.
Inputs are simulated counts, ages of cases and household surveys only: no parameter labels, no HMC teacher, no calibration. Test data are never opened here.
The state is saved after every epoch; the same command with --resume continues an interrupted run. Data and random numbers of every epoch depend only on the seed and
the epoch, so a continued run gives the same network as an uninterrupted one."""
import argparse, hashlib, json, math, time
from pathlib import Path
import torch
import age_vae as G, household_vae as V, household_vae2 as W, train_household_vae as T
ROOT = G.A.ROOT / 'results_age/vae_20261226'
LOSS = {'elbo': V.elbo, 'elbo2': W.loss, 'wake2': W.wake_loss}


class Trainer(T.Trainer):
    def save(self, k, e, m, opt, sched): torch.save({'phase': k, 'done': e, 'model': m.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'best': self.best, 'hist': self.hist, 'epoch': self.epoch, 'seconds': time.time() - self.start}, self.out / 'state.tmp'); (self.out / 'state.tmp').rename(self.out / 'state.pt')

    def run(self, m, k, ph, name, state=None):
        """As Trainer.run of train_household_vae.py, with a saved state after every epoch."""
        par = [p for p in m.parameters() if p.requires_grad]; opt = torch.optim.Adam(par, lr=ph['lr']); steps = ph['epochs'] * (T.SIZE // T.BATCH); f = LOSS[ph['objective']]; first = 0
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / max(1, ph['warmup'])) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, k / steps)))))
        if state: m.load_state_dict(state['model']); opt.load_state_dict(state['opt']); sched.load_state_dict(state['sched']); first = state['done']
        for e in range(first, ph['epochs']):
            s = self.simulate(T.SIZE, 40_000_000 + self.seed * 100_000 + self.epoch, self.design); torch.manual_seed(50_000_000 + self.seed * 100_000 + self.epoch); self.epoch += 1; tot = 0
            for ix in torch.randperm(T.SIZE).split(T.BATCH):
                opt.zero_grad(); loss = f(m, s['y'][ix], s['c'][ix], ph['draws'])
                if not torch.isfinite(loss): raise RuntimeError(f'nonfinite loss at epoch {self.epoch}')
                loss.backward(); torch.nn.utils.clip_grad_norm_(par, ph['clip'], error_if_nonfinite=True); opt.step(); sched.step(); tot += loss.item() * T.BATCH / T.SIZE
            if (e + 1) % ph['validate_every'] == 0 or e + 1 == ph['epochs']: self.validate(m, ph['objective'], tot, name)
            self.save(k, e + 1, m, opt, sched)


def second(first, seed, epochs):
    """Second-stage network with the starting weights that an uninterrupted run gives it: the random numbers of the last epoch of stage 1 are drawn first."""
    torch.manual_seed(50_000_000 + seed * 100_000 + epochs - 1); torch.randperm(T.SIZE); [torch.randn(4, T.BATCH, G.T + G.C) for _ in range(T.SIZE // T.BATCH)]; return W.Model(first)


def train(design, seed, out, protocol, phases, resume):
    read = lambda f: torch.load(out / f, weights_only=False); m = G.Model(design); t = Trainer(design, seed, out, protocol, G.simulate); st = read('state.pt') if resume and (out / 'state.pt').exists() else None; k = 0
    if st: t.best, t.hist, t.epoch, t.start, k = st['best'], st['hist'], st['epoch'], time.time() - st['seconds'], st['phase']
    elif resume:                                                              # runs started before the state was saved: continue at the start of the last phase that can be repeated exactly
        t.hist = json.loads((out / 'history.json').read_text()); at = read('model.pt')['at'] if (out / 'model.pt').exists() else 'none'; k = 2 if at.startswith('elbo2') and t.hist[-1]['epoch'] >= phases[0]['epochs'] + phases[1]['epochs'] else 1
        t.epoch = sum(p['epochs'] for p in phases[:k]); t.hist = [h for h in t.hist if h['epoch'] <= t.epoch]; assert t.hist[-1]['epoch'] == t.epoch; t.start = time.time() - t.hist[-1]['seconds']; t.best = read('model.pt')['validation'] if k == 2 else math.inf
    else: q = G.simulate(4096, 40_000_000 + seed * 100_000 + 99_999, design); m.fit_scaler(q['y'], q['c']); t.best = math.inf; t.validate(m, 'init', None, 'stage1.pt')
    if k == 0: t.run(m, 0, phases[0], 'stage1.pt', st); st = None
    m.load_state_dict(read('stage1.pt')['model']); w = second(m, seed, phases[0]['epochs'])
    if k <= 1:
        if not (st and k == 1): t.best = math.inf
        t.run(w, 1, phases[1], 'model.pt', st); st = None; (out / 'model.pt').replace(out / 'elbo2.pt'); torch.save(read('elbo2.pt'), out / 'model.pt')
    if not (st and k == 2): w.load_state_dict(read('model.pt')['model'])
    t.run(w, 2, phases[2], 'model.pt', st); return t


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('design', choices=list(G.DESIGNS)); ap.add_argument('--seed', type=int, required=True); ap.add_argument('--out', required=True); ap.add_argument('--root', default=str(ROOT)); ap.add_argument('--epochs', type=int, nargs=3, default=(120, 20, 10)); ap.add_argument('--threads', type=int, default=2); ap.add_argument('--resume', action='store_true'); a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); out = Path(a.root) / a.out; a.resume &= (out / 'history.json').exists(); out.mkdir(parents=True, exist_ok=a.resume)
    phases = [{'objective': 'elbo', 'epochs': a.epochs[0], 'draws': 8, 'lr': 1e-3, 'warmup': 200, 'clip': 10, 'validate_every': 10}, {'objective': 'elbo2', 'epochs': a.epochs[1], 'draws': 8, 'lr': 2e-3, 'warmup': 50, 'clip': 5, 'validate_every': 5}, {'objective': 'wake2', 'epochs': a.epochs[2], 'draws': 64, 'lr': 5e-4, 'warmup': 1, 'clip': 5, 'validate_every': 5}]
    protocol = {'model': 'age_model.hpp', 'design': a.design, 'seed': a.seed, 'phases': phases, 'outbreaks_per_epoch': T.SIZE, 'batch': T.BATCH, 'validation': {'seed': T.VAL_SEED, 'n': T.VAL_N, 'draws': 128}, 'selection': 'smallest importance-weighted bound on simulated validation data, within each stage', 'labels': False, 'teacher': False, 'calibration': False}; (out / 'protocol.json').write_text(json.dumps(protocol, indent=2)); t = train(a.design, a.seed, out, protocol, phases, a.resume)
    (out / 'complete.json').write_text(json.dumps({'best': t.best, 'seconds': time.time() - t.start, 'sha256': {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in ('stage1.pt', 'model.pt')}}, indent=2)); (out / 'state.pt').unlink()
