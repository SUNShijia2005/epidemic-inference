"""Re-evaluate the report's frozen checkpoints; regenerate figures and metrics.

Only counts enter the encoder. Stored truths are accessed for evaluation.
Original scripts and weights remain unchanged; all outputs go into a new folder.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'epidemic_mpl'))
os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, str(ROOT/'src'))
CONF = Path('results_brownian/alpha_priority_20261013/confirmation')
SHAPES = Path('results_brownian/beta_shapes_20261014')
WAKE = Path('results_brownian/joint_iwae_20261013/wake/model.pt')
PRIORITY = Path('results_brownian/alpha_priority_20261013/priority/model.pt')

def verify_sources():
    manifest = json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    for name, info in manifest.items():
        actual = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        if actual != info['sha256']:
            raise RuntimeError('Source or reference file changed: ' + name)
    print(f'PASS: {len(manifest)} original source/reference files verified.', flush=True)

def compare_arrays(actual, expected, rtol=2e-5, atol=2e-6):
    import numpy as np
    result = {}
    if set(actual) != set(expected):
        raise AssertionError('Array keys differ')
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], rtol=rtol, atol=atol, err_msg=key)
        result[key] = float(np.max(np.abs(actual[key] - expected[key])))
    return result

def compare_json(actual, expected):
    import numpy as np
    if isinstance(expected, dict):
        for key in expected:
            compare_json(actual[key], expected[key])
    elif isinstance(expected, (list, int, float)) and not isinstance(expected, bool):
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
    elif actual != expected:
        raise AssertionError(f'{actual!r} != {expected!r}')

def load_npz(path):
    import numpy as np
    with np.load(path) as data:
        return {k: data[k] for k in data.files}

def evaluate(output, regenerate):
    import numpy as np
    import scipy
    import torch
    import matplotlib
    import brownian_joint_attention as A
    import brownian_joint_conditional as C
    from evaluate_brownian_joint_upgrade import metrics

    verify_sources()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    destination = output/CONF
    destination.mkdir(parents=True)
    torch.set_num_threads(1)
    started = time.perf_counter()
    checks = {'mode': 'frozen checkpoint re-evaluation, not retraining',
              'environment': {'python': sys.version, 'torch': torch.__version__,
                              'numpy': np.__version__, 'scipy': scipy.__version__,
                              'matplotlib': matplotlib.__version__}}
    stored = load_npz(ROOT/CONF/'test_data.npz')
    if regenerate:
        print('Regenerating 4,096 confirmation outbreaks with seed 1540001...', flush=True)
        fresh = {k: v.numpy() for k, v in C.J.simulate(4096, 1540001).items()}
        checks['regenerated_data_max_abs_difference'] = compare_arrays(fresh, stored, rtol=0, atol=0)
        raw = fresh
    else:
        raw = stored
    data = {k: torch.from_numpy(v) for k, v in raw.items()}
    np.savez_compressed(destination/'test_data.npz', **raw)
    bootstrap = np.random.default_rng(1540002).integers(0, 4096, (1000, 4096))
    results, predictions = {}, {}
    fingerprints = json.loads((ROOT/'reference/prediction_fingerprints.json').read_text())
    checks['prediction_first32_max_abs_difference'] = {}
    checks['full_prediction_array_hash_matches'] = {}
    for name, checkpoint in [('current', WAKE), ('priority', PRIORITY)]:
        print(f'Inferring alpha/beta for all 4,096 curves: {name}...', flush=True)
        model = A.Model()
        model.load_state_dict(torch.load(ROOT/checkpoint, map_location='cpu', weights_only=False)['model'])
        model.eval()
        with torch.no_grad():
            p = C.predict(model, data['y'])
        predictions[name] = p
        arrays = {k: v.numpy() for k, v in p.items()}
        np.savez_compressed(destination/(name+'_predictions.npz'), **arrays)
        results[name] = metrics(data, p, bootstrap)
        results[name]['alpha']['regression_slope'] = float(np.polyfit(raw['alpha'], arrays['alpha_mean'], 1)[0])
        checks['prediction_first32_max_abs_difference'][name] = compare_arrays(
            {k: v[:32] for k, v in arrays.items()},
            load_npz(ROOT/'reference'/f'{name}_first32_predictions.npz'))
        checks['full_prediction_array_hash_matches'][name] = {
            k: hashlib.sha256(v.tobytes()).hexdigest() == fingerprints[name][k]['sha256_array']
            for k, v in arrays.items()}
        target = output/checkpoint
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/checkpoint, target)
        print(name, results[name], flush=True)
    paired = {}
    for par in ['alpha', 'beta']:
        errors = [(predictions[n][par+'_mean']-data[par]).square().reshape(4096, -1).mean(1).numpy()
                  for n in ['priority', 'current']]
        delta = np.sqrt(errors[0][bootstrap].mean(1))-np.sqrt(errors[1][bootstrap].mean(1))
        paired[par] = {'rmse_delta': results['priority'][par]['rmse']-results['current'][par]['rmse'],
                       'paired95_ci': np.quantile(delta, [.025, .975]).tolist()}
    promote = (paired['alpha']['paired95_ci'][1] < 0 and
               paired['beta']['paired95_ci'][1] < .002*results['current']['beta']['rmse'] and
               all(results['priority'][p]['interval_score90'] <= results['current'][p]['interval_score90']
                   and results['priority'][p]['coverage90'] >= results['current'][p]['coverage90']-.01
                   for p in ['alpha', 'beta']))
    decision = {'promote': bool(promote), 'paired': paired}
    for name, value in [('metrics', results), ('paired_comparisons', paired), ('decision', decision)]:
        (destination/(name+'.json')).write_text(json.dumps(value, indent=2))
        compare_json(value, json.loads((ROOT/CONF/(name+'.json')).read_text()))
    checks['all_confirmation_metrics_and_paired_comparisons_match'] = True
    checks['candidate_promoted'] = bool(promote)
    print('Computing joint-posterior R and plotting all report figures...', flush=True)
    for script in ['plot_reproduction_recovery.py', 'plot_joint_parameter_summary.py', 'evaluate_beta_shapes.py']:
        subprocess.run([sys.executable, str(ROOT/'src'/script)], cwd=output, check=True)
    checks['R_max_abs_difference'] = compare_arrays(
        load_npz(output/CONF/'reproduction/predictions.npz'),
        load_npz(ROOT/CONF/'reproduction/predictions.npz'))
    checks['shape_data_max_abs_difference'] = compare_arrays(
        load_npz(output/SHAPES/'test_data.npz'), load_npz(ROOT/SHAPES/'test_data.npz'), rtol=0, atol=0)
    checks['shape_prediction_max_abs_difference'] = compare_arrays(
        load_npz(output/SHAPES/'predictions.npz'), load_npz(ROOT/SHAPES/'predictions.npz'))
    compare_json(json.loads((output/SHAPES/'metrics.json').read_text()),
                 json.loads((ROOT/SHAPES/'metrics.json').read_text()))
    figures = output/'figures'
    figures.mkdir()
    for source, stem in [(CONF/'all_parameter_recovery', '01_all_parameters'),
                         (CONF/'reproduction/R_trajectories', '02_R_trajectories'),
                         (SHAPES/'beta_trajectories', '04_beta_sine_step')]:
        for ext in ['png', 'pdf']:
            shutil.copyfile(output/(str(source)+'.'+ext), figures/(stem+'.'+ext))
    with (output/'report_metrics.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['measure', 'default_wake', 'alpha_priority_candidate'])
        for par, key in [('alpha','rmse'),('alpha','correlation'),('alpha','coverage90'),
                         ('beta','rmse'),('beta','coverage90')]:
            writer.writerow([par+'_'+key, results['current'][par][key], results['priority'][par][key]])
    checks['seconds'] = time.perf_counter()-started
    checks['passed'] = True
    (output/'verification.json').write_text(json.dumps(checks, indent=2))
    verify_sources()
    print('PASS. Generated results:', output, flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--out', type=Path, default=ROOT/'reproduced')
    parser.add_argument('--regenerate-data', action='store_true',
                        help='Regenerate confirmation cases, requiring exact agreement with archived data.')
    args = parser.parse_args()
    if args.verify_only:
        verify_sources()
    else:
        evaluate(args.out, args.regenerate_data)

if __name__ == '__main__':
    main()
