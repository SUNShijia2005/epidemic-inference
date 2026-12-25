"""Job runner for the ABC study. Two worker processes, no shared pool, so one failure cannot leave the rest waiting.
Every outbreak is written by an atomic rename and skipped if it already exists: the same command resumes after a stop.
A worker that fails or produces nothing for STALL seconds is restarted, at most three times, and this is logged.
usage: python src/abc_run.py jobs.json      (list of {"name","command":[...],"out","n"}; "{first}" and "{stride}" are filled in)"""
import json, os, signal, subprocess, sys, time
from pathlib import Path
STALL, SLOTS, MIN_FREE = 1500, 2, 700


def free_mb():
    try: return next(int(l.split()[1]) // 1024 for l in open('/proc/meminfo') if l.startswith('MemAvailable'))
    except OSError: return 10 ** 6                                          # not Linux: no check
def rss_mb(pid):
    try: return next(int(l.split()[1]) // 1024 for l in open(f'/proc/{pid}/status') if l.startswith('VmRSS'))
    except Exception: return 0


def main(path):
    jobs = json.loads(Path(path).read_text()); base = Path(path).with_suffix(''); log = open(str(base) + '.log', 'a'); say = lambda *a: (print(time.strftime('[%H:%M:%S]'), *a, file=log, flush=True))
    parts = [{'job': j, 'first': f, 'tries': 0} for j in jobs for f in range(SLOTS)]; [Path(j['out']).mkdir(parents=True, exist_ok=True) for j in jobs]; running = []; start = time.time(); last_status = 0
    count = lambda j, f=None: sum(1 for k in range(0 if f is None else f, j['n'], 1 if f is None else SLOTS) if (Path(j['out']) / f'{k:04d}.json').exists())
    say(f'start, {len(jobs)} jobs, {os.getpid()=}')
    while parts or running:
        while parts and len(running) < SLOTS and free_mb() > MIN_FREE:
            p = parts.pop(0); need = len(range(p['first'], p['job']['n'], SLOTS))
            if count(p['job'], p['first']) == need: continue
            c = [str(x).replace('{first}', str(p['first'])).replace('{stride}', str(SLOTS)) for x in p['job']['command']]; p['err'] = open(str(base) + f".{p['job']['name']}.{p['first']}.err", 'a')
            p['proc'] = subprocess.Popen(c, stdout=subprocess.DEVNULL, stderr=p['err'], start_new_session=True); p['t0'] = p['seen'] = time.time(); p['done'] = count(p['job'], p['first']); p['peak'] = 0; running.append(p); say('run', p['job']['name'], 'part', p['first'], 'pid', p['proc'].pid)
        time.sleep(3)
        for p in list(running):
            d = count(p['job'], p['first']); p['peak'] = max(p['peak'], rss_mb(p['proc'].pid)); now = time.time(); code = p['proc'].poll()
            if d > p['done']: p['done'], p['seen'] = d, now
            stalled = code is None and now - p['seen'] > STALL
            if stalled: os.killpg(p['proc'].pid, signal.SIGKILL); p['proc'].wait(); code = -99
            if code is None: continue
            running.remove(p); need = len(range(p['first'], p['job']['n'], SLOTS)); say('end', p['job']['name'], 'part', p['first'], 'exit', code, f'{d}/{need} done', f"{now - p['t0']:.0f}s, peak {p['peak']} MB")
            if d < need:
                p['tries'] += 1
                if p['tries'] <= 3: say('RESTART', p['job']['name'], 'part', p['first'], 'stalled' if stalled else 'failed'); parts.insert(0, p)
                else: say('GIVE UP', p['job']['name'], 'part', p['first'])
        if time.time() - last_status > 20:
            last_status = time.time(); s = {'time': time.strftime('%H:%M:%S'), 'elapsed_min': round((time.time() - start) / 60, 1), 'free_mb': free_mb(), 'running': [f"{p['job']['name']}:{p['first']} rss {rss_mb(p['proc'].pid)} MB, last output {time.time() - p['seen']:.0f}s ago" for p in running], 'done': {j['name']: f"{count(j)}/{j['n']}" for j in jobs}}
            Path(str(base) + '.status.json').write_text(json.dumps(s, indent=1))
    say('ALL DONE', {j['name']: f"{count(j)}/{j['n']}" for j in jobs}); Path(str(base) + '.status.json').write_text(json.dumps({'time': time.strftime('%H:%M:%S'), 'finished': True, 'done': {j['name']: f"{count(j)}/{j['n']}" for j in jobs}}, indent=1))


if __name__ == '__main__': main(sys.argv[1])
