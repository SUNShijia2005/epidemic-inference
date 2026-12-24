"""Project entry point. Keep relative experiment paths anchored to the project."""
from pathlib import Path
import argparse
import os
import runpy
import sys

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    'evaluate-brownian-joint-repeat': 'evaluate_brownian_joint_repeat.py',
    'evaluate-brownian-joint-upgrade': 'evaluate_brownian_joint_upgrade.py',
    'train-brownian-joint-flexible': 'train_brownian_joint_flexible.py',
    'train-brownian-joint-curved': 'train_brownian_joint_curved.py',
    'train-brownian-joint-coupled': 'train_brownian_joint_coupled.py',
    'train-brownian-joint': 'train_brownian_joint.py',
    'continue-brownian-temporal': 'continue_brownian_temporal.py',
    'evaluate-brownian-repeat': 'evaluate_brownian_repeat.py',
    'train-brownian-temporal': 'train_brownian_temporal.py',
    'refine-brownian-local': 'refine_brownian_posterior.py',
    'evaluate-brownian-local': 'evaluate_brownian_local.py',
    'compare-brownian-mcmc': 'compare_brownian_mcmc.py',
    'analyze-brownian-mcmc': 'analyze_brownian_mcmc.py',
    'calibrate-brownian': 'calibrate_brownian_intervals.py',
    'train-brownian-precision': 'train_brownian_precision.py',
    'check-brownian-coverage': 'check_brownian_coverage.py',
    'train-brownian-markov': 'train_brownian_markov.py',
    'improve-brownian': 'improve_brownian_beta.py',
    'diagnose-brownian': 'diagnose_brownian_posterior.py',
    'experiment-brownian': 'experiment_brownian_beta.py',
    'predict-brownian': 'predict_brownian_beta.py',
    'predict': 'infer_elbo_only.py',
    'plot': 'plot_parameter_recovery.py',
    'train-base': 'train_elbo_only.py',
    'train-curved': 'train_curved_elbo.py',
    'train-fresh': 'train_fresh_elbo.py',
    'train-sampling': 'train_sampling_elbo.py',
    'evaluate-sampling': 'evaluate_sampling_elbo.py',
    'train-temperature': 'train_temperature_beta.py',
    'evaluate-temperature': 'evaluate_temperature_beta.py',
    'plot-temperature': 'plot_temperature_beta.py',
    'predict-temperature': 'predict_temperature_beta.py',
    'improve-temperature': 'improve_temperature_beta.py',
    'evaluate-temperature-improvement': 'evaluate_temperature_improvement.py',
    'plot-temperature-improvement': 'plot_temperature_improvement.py',
    'train-temperature-curved': 'train_temperature_curved.py',
    'evaluate-temperature-curved': 'evaluate_temperature_curved.py',
    'plot-temperature-curved': 'plot_temperature_curved.py',
    'predict-temperature-curved': 'predict_temperature_curved.py',
}

def main():
    parser = argparse.ArgumentParser(description='Hybrid SIR VAE project commands. Input/output paths are relative to the project root.')
    parser.add_argument('command', choices=COMMANDS)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    script = ROOT / 'src' / COMMANDS[args.command]
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / 'src'))
    sys.argv = [str(script), *args.arguments]
    runpy.run_path(str(script), run_name='__main__')

if __name__ == '__main__':
    main()
