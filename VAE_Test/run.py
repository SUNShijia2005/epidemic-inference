"""Test the counts-only VAE on one series or reproduce the report."""
import argparse
import csv
from pathlib import Path

import reproduce

ROOT = Path(__file__).resolve().parent


def read_counts(path):
    import numpy as np

    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != ["cases"]:
            raise ValueError("Expected a one-column CSV with the header cases.")
        values = []
        for day, row in enumerate(rows):
            value = (row["cases"] or "").strip()
            if None in row or not value.isascii() or not value.isdigit():
                raise ValueError(f"Expected one nonnegative integer at day {day}.")
            values.append(int(value))
    if len(values) != 120:
        raise ValueError(f"Expected 120 daily counts, found {len(values)}.")
    return np.asarray(values, dtype=np.float32)


def predict(counts, out):
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import brownian_joint_attention as vae

    torch.set_num_threads(1)
    model = vae.Model()
    checkpoint = torch.load(ROOT / reproduce.WAKE, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    result = vae.predict(model, counts)
    alpha, lower, upper = (result[k].item() for k in ("alpha_mean", "alpha_lo90", "alpha_hi90"))
    beta, lo, hi = (result[k][0].numpy() for k in ("beta_mean", "beta_lo90", "beta_hi90"))
    days = np.arange(120)

    out.mkdir(exist_ok=False, parents=True)
    with (out / "alpha.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["alpha_mean", "alpha_lo90", "alpha_hi90"])
        writer.writerow([alpha, lower, upper])
    np.savetxt(out / "beta.csv", np.column_stack((days, counts, beta, lo, hi)),
               delimiter=",", header="day,cases,beta_mean,beta_lo90,beta_hi90",
               comments="", fmt=["%d", "%d", "%.10g", "%.10g", "%.10g"])
    fig, (obs, fit) = plt.subplots(2, 1, sharex=True, figsize=(8, 5), constrained_layout=True)
    obs.bar(days, counts, color="#425e70")
    obs.set_ylabel("Reported cases")
    fit.fill_between(days, lo, hi, color="#45949d", alpha=.25, label="90% interval")
    fit.plot(days, beta, color="#207580", label="Posterior mean")
    fit.set(xlabel="Day", ylabel="Transmission rate β(t)", xlim=(-1, 120))
    fit.legend()
    fig.savefig(out / "prediction.png", dpi=150)
    plt.close(fig)
    print(f"Default wake | alpha = {alpha:.5f} (90% interval {lower:.5f}–{upper:.5f})")
    print(f"Saved prediction.png, alpha.csv and beta.csv to {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--counts", type=Path, help="One-column CSV headed cases, 120 days")
    mode.add_argument("--report", action="store_true", help="Re-evaluate both frozen models")
    parser.add_argument("--out", type=Path, help="Choose a new output folder")
    args = parser.parse_args()
    out = args.out or Path("report_output" if args.report else "sample_output")
    if out.exists():
        parser.error(f"{out} exists. Use --out with a new folder name.")
    if args.report:
        reproduce.evaluate(out, regenerate=False)
    else:
        try:
            counts = read_counts(args.counts or ROOT / "example_counts.csv")
        except (OSError, ValueError) as error:
            parser.error(str(error))
        predict(counts, out)


if __name__ == "__main__":
    main()
