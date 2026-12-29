"""
Health check of the data: check_training_data.py
================================================================================
Runs in a few seconds and confirms that the generated (θ, x) training set is sound. It checks four things:
  1. Samples without an epidemic: the 40 initial infections sometimes die out at once, so incidence is all 0 or tiny.
     Such samples are pure noise for the VAE. If there are too many, act (larger I0, or filter them out).
  2. Prior coverage: do R0, SAR, rho, etc. fill the prior range (no gaps, no collapse).
  3. Do θ and x contain NaN / Inf (numerical blow-up)?
  4. Household signal: the higher the SAR, the larger the share of size-2 households with both members infected.
     This is the key signal in the proposal from which the network can learn beta_h; the plot confirms that it really exists.

Usage:
  python check_training_data.py --dir ./training_data
"""

import argparse
import glob
import os

import numpy as np
import matplotlib.pyplot as plt


def load_all(data_dir):
    paths = sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")))
    if not paths:
        raise SystemExit(f"{data_dir} contains no shard_*.npz")
    scal, q, inc, hh = [], [], [], []
    names = None
    for p in paths:
        d = np.load(p, allow_pickle=True)
        scal.append(d["theta_scalars"]); q.append(d["q"])
        inc.append(d["incidence"]); hh.append(d["hh_finalsize"])
        if names is None:
            names = list(d["theta_scalar_names"])
    return (np.concatenate(scal), np.concatenate(q),
            np.concatenate(inc), np.concatenate(hh), names, len(paths))


def hh_index(size, k, sizes=(1, 2, 3, 4, 5, 6)):
    return sum(s + 1 for s in sizes if s < size) + k


def main(data_dir):
    scal, q, inc, hh, names, n_shards = load_all(data_dir)
    n = len(scal)
    idx = {nm: i for i, nm in enumerate(names)}
    R0 = scal[:, idx["R0"]]; SAR = scal[:, idx["SAR"]]
    rho = scal[:, idx["rho"]]; alpha = scal[:, idx["alpha"]]

    print(f"===== Health check of the data: {data_dir} =====")
    print(f"{n_shards} shards, number of samples {n}")
    print(f"incidence shape {inc.shape}, hh_finalsize shape {hh.shape}, q shape {q.shape}")

    # 1. NaN / Inf
    bad_theta = (~np.isfinite(scal)).any(1) | (~np.isfinite(q)).any(1)
    bad_x = (~np.isfinite(inc)).any((1, 2)) | (~np.isfinite(hh)).any(1)
    print(f"\n[1] numerical check: samples with NaN/Inf in θ {bad_theta.sum()}, "
          f"samples with NaN/Inf in x {bad_x.sum()}  "
          f"{'✅ clean' if (bad_theta.sum()+bad_x.sum())==0 else '⚠️ problem found'}")

    # 2. no epidemic: total number of reports over the whole incidence curve
    total_reported = inc.sum((1, 2))       # total reported cases of each sample
    dead = total_reported == 0
    tiny = total_reported < 5              # almost no epidemic
    print(f"\n[2] epidemic size (total reported cases / sample):")
    print(f"    median {np.median(total_reported):.0f}, "
          f"5% quantile {np.percentile(total_reported,5):.0f}, "
          f"95% quantile {np.percentile(total_reported,95):.0f}")
    print(f"    samples without any report (=0): {dead.sum()} ({dead.mean()*100:.1f}%)")
    print(f"    samples with almost no epidemic (<5): {tiny.sum()} ({tiny.mean()*100:.1f}%)")
    if tiny.mean() > 0.15:
        print("    ⚠️ share of samples with no or a tiny epidemic is high (>15%). They carry little information for the VAE.")
        print("       options: raise the initial infections in simulate above 40, or downsample these samples in training.")
    else:
        print("    ✅ share of samples without an epidemic is acceptable.")

    # 3. prior coverage
    print(f"\n[3] prior coverage (should be full, without gaps):")
    for nm, v, lo, hi in [("R0", R0, 1.2, 2.3), ("SAR", SAR, 0.02, 0.19),
                          ("rho", rho, 0.005, 0.05)]:
        print(f"    {nm:>4}: [{v.min():.3f}, {v.max():.3f}]  "
              f"(prior range about [{lo}, {hi}])  mean {v.mean():.3f}")

    # 4. household signal: SAR vs share of size-2 households with both members infected
    both2 = hh[:, hh_index(2, 2)]
    # Uses only samples with an epidemic; the household share means nothing in empty samples
    live = ~tiny
    if live.sum() > 10:
        corr = np.corrcoef(SAR[live], both2[live])[0, 1]
        print(f"\n[4] signal for households: corr(SAR, P(both|size-2)) = {corr:.3f}  "
              f"{'✅ positive correlation, the signal is there' if corr > 0.2 else '⚠️ weak correlation, needs checking'}")
    else:
        corr = np.nan
        print("\n[4] too few valid samples, household signal check skipped")

    # ---- Draw 4 panels ----
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    ax[0, 0].hist(np.log10(np.maximum(total_reported, 0.5)), bins=40, color="#4c72b0")
    ax[0, 0].set_title(f"total reported per sample (log10)\n"
                       f"dead={dead.mean()*100:.1f}%, tiny(<5)={tiny.mean()*100:.1f}%")
    ax[0, 0].set_xlabel("log10(total reported cases)")

    ax[0, 1].hist(R0, bins=40, color="#55a868")
    ax[0, 1].set_title("R0 prior coverage"); ax[0, 1].set_xlabel("R0")

    ax[1, 0].hist(SAR * 100, bins=40, color="#c44e52")
    ax[1, 0].set_title("SAR prior coverage"); ax[1, 0].set_xlabel("SAR (%)")

    if live.sum() > 10:
        ax[1, 1].scatter(SAR[live] * 100, both2[live] * 100, s=6, alpha=0.3,
                         c=R0[live], cmap="viridis")
        ax[1, 1].set_title(f"household signal (corr={corr:.2f})\n"
                           "P(both infected | size-2) vs SAR")
        ax[1, 1].set_xlabel("SAR (%)")
        ax[1, 1].set_ylabel("P(both | size-2) (%)")

    plt.tight_layout()
    out = os.path.join(data_dir, "data_health_check.png")
    plt.savefig(out, dpi=120)
    print(f"\nfigure saved as {out}")

    # ---- Summary in one line ----
    ok = (bad_theta.sum() + bad_x.sum() == 0) and tiny.mean() <= 0.15 \
         and (np.isnan(corr) or corr > 0.2)
    print("\n" + ("✅ Overall: the data are sound and can be used to train the VAE."
                  if ok else
                  "⚠️ Overall: some points need attention, see the ⚠️ marks above."))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default="./training_data")
    main(ap.parse_args().dir)