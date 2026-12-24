"""Infer beta(t) from an NPZ containing only required y and temperature arrays."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import temperature_beta_vae as T

def main():
    ap=argparse.ArgumentParser();ap.add_argument('observations',help='.npz with y and temperature, each shape (N,120) or (120,)')
    ap.add_argument('--checkpoint');ap.add_argument('--output',default='results_temperature/prediction.npz')
    a=ap.parse_args();torch.set_num_threads(1)
    path=a.checkpoint or json.loads(Path('results_temperature/evaluation/selection.json').read_text())['checkpoint']
    with np.load(a.observations) as d:
        result=T.predict(T.load_model(path),d['y'],d['temperature'])
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,**result);print(f'Saved one-pass beta(t) posterior summaries to {out}')

if __name__=='__main__':main()
