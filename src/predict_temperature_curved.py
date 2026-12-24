"""One encoder pass, no parameter truth or test-time fitting."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
import temperature_curved_vae as C

def main():
    ap=argparse.ArgumentParser();ap.add_argument('observations');ap.add_argument('--checkpoint');ap.add_argument('--output',default='results_temperature/curved/prediction.npz');a=ap.parse_args()
    torch.set_num_threads(1)
    path=a.checkpoint or json.loads(Path('results_temperature/curved/evaluation/selection.json').read_text())['checkpoint']
    with np.load(a.observations) as d:p=C.predict(C.load_model(path),d['y'],d['temperature'])
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(out,**p)
    print(f'Saved one-pass posterior summaries: {out}')
if __name__=='__main__':main()
