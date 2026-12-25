"""Cost of one outbreak on ONE otherwise idle core. Run alone (nothing else on the machine).
Eight outbreaks spread evenly over the ranking by total reports; every program starts cold and is timed from outside."""
import json, os, subprocess, sys, tempfile, threading, time
from pathlib import Path
import numpy as np
from abc_study import OLD, OUT, RAW, MAIN
HMC = '/tmp/joint_hmc_rk4'; CORE = {1}
PYTHON = sys.executable


def child(cmd):
    """Wall time, CPU time and peak memory of one child process, pinned to one core. Memory is read from the kernel while the
    program runs (VmHWM), because the rusage value would include the memory of this Python process at the fork."""
    t = time.perf_counter(); p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, preexec_fn=lambda: os.sched_setaffinity(0, CORE), env={**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}); peak = [0.]
    def watch():
        while p.returncode is None:
            try: peak[0] = max(peak[0], next(int(l.split()[1]) / 1024 for l in open(f'/proc/{p.pid}/status') if l.startswith('VmHWM')))
            except (OSError, StopIteration): return
            time.sleep(.1)
    w = threading.Timer(.05, watch); w.daemon = True; w.start(); out = p.stdout.read(); _, status, r = os.wait4(p.pid, 0); wall = time.perf_counter() - t; p.returncode = status; assert status == 0, cmd; return {'wall': wall, 'cpu': r.ru_utime + r.ru_stime, 'peak_mb': peak[0]}, out.decode()


VAE = '''
import sys, time, json; t0 = time.perf_counter()
import numpy as np, torch; sys.path.insert(0, "src"); torch.set_num_threads(1)
import brownian_joint_iwae as I, joint_rk4 as R
from rk4_posterior import load
m = load(sys.argv[1]); y = torch.as_tensor(np.load(sys.argv[2]), dtype=torch.float32); ids = [int(i) for i in sys.argv[3].split(",")]; t1 = time.perf_counter(); one = []
def infer(v, n):
    w, _ = I.draw(m(v), m.A, n); b, a = R.path_and_alpha(w); q = torch.tensor([.05, .5, .95])
    return [(x.mean(0), torch.quantile(x, q, 0)) for x in (a, b, b / a[..., None])]
with torch.no_grad():
    infer(y[ids[:1]], 4000)                                              # first call sets up torch; not counted
    for i in ids: t = time.perf_counter(); infer(y[i:i+1], 4000); one.append(time.perf_counter() - t)
    enc = []
    for i in ids: t = time.perf_counter(); m(y[i:i+1]); enc.append(time.perf_counter() - t)
    peak = lambda: next(int(l.split()[1]) / 1024 for l in open("/proc/self/status") if l.startswith("VmHWM")); p1 = peak()
    t = time.perf_counter(); [infer(b, 4000) for b in y.split(16)]; allb = time.perf_counter() - t
print(json.dumps({"peak_mb_one_at_a_time": p1, "peak_mb_batches_of_16": peak(), "start_seconds": t1 - t0, "one_outbreak": one, "encoder_only": enc, "batch_256_seconds": allb}))
'''


def main(abc_configs):
    y = np.load(OLD / 'hmc/observations.npy'); ids = np.argsort(y.sum(1), kind='stable')[np.linspace(16, 239, 8).round().astype(int)].tolist(); res = {'outbreaks': ids, 'total_reports': y[ids].sum(1).astype(int).tolist(), 'cpu': next(l.split(':')[1].strip() for l in open('/proc/cpuinfo') if 'model name' in l), 'cores_used': 1}
    r, out = child([PYTHON, '-c', VAE, OLD / f'seed{MAIN}/model.pt', OLD / 'hmc/observations.npy', ','.join(map(str, ids))]); res['vae'] = {**json.loads(out), **r}; print('vae', res['vae'], flush=True)
    def programs(i):                                                   # a fresh output folder each time: the programs skip finished outbreaks
        yield 'hmc', [HMC, RAW / 'formal_hmc.bin', tempfile.mkdtemp(), i, i + 1, 1000, 1500, 1650101, .25]
        for name, c in abc_configs.items(): yield name, [c[0], RAW / 'formal.bin', tempfile.mkdtemp(), i, 1, i + 1, *c[6:]]
    for i in ids:
        for name, cmd in programs(i): r, _ = child(cmd); assert r['wall'] > 1, 'the program did nothing'; res.setdefault(name, []).append(r); print(i, name, {k: round(v, 2) for k, v in r.items()}, flush=True)
    t = time.perf_counter()
    from identifiability_noisy import laplace
    with np.errstate(all='ignore'): [laplace(y[i].astype(float), .05) for i in ids]
    res['laplace_preconditioner_seconds'] = (time.perf_counter() - t) / len(ids); (OUT / 'timing.json').write_text(json.dumps(res, indent=1)); print('done')


if __name__ == '__main__':
    P = json.loads((OUT / 'protocol.json').read_text()); jobs = {j['name']: j['command'] for j in json.loads(Path(RAW / 'runs/formal.json').read_text())}; main({n: jobs[n] for n in P['timed_configurations']})
