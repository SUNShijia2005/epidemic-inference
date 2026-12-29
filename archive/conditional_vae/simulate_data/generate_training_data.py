"""
Generation of training data at large scale: generate (θ, x) at scale
================================================================================
Draws θ from the prior π(θ) anchored in the literature and uses the shared tau-leaping simulator + observation model to generate
x = {incidence, hh_finalsize}: large numbers of (θ, x) pairs, as the training set of the conditional VAE
/ material for comparison with ABC-MCMC. Follows proposal §3.2 / §3.3 / §3.5.

Depends on: epidemic_simulator.py (same folder; it already contains the original sir_age_hh / observation_model /
simulate_interface, three files).

================================================================================
[How θ is recorded, following the targets of inference in the proposal, ϑ = (q, α, βc, βh, ψM, ψH)]
================================================================================
The regression targets of the proposal are ϑ itself plus the observation nuisance parameters; R0/SAR correspond one-to-one to βc/βh
as derived quantities (fully collinear), for diagnosis only, not as regression targets. This file therefore stores θ in three groups:

  THETA_TARGETS_SCALAR : scalar targets of inference + observation nuisance
      beta_c, beta_h, alpha, psi_H,          ← scalar part of ϑ
      rho, delay_mean, nb_size               ← observation nuisance (inferred, then marginalized)
  THETA_TARGETS_VECTOR : vector targets of inference
      q     (length A)                          ← susceptibility by age
      psi_M (length 2)                          ← shape of the age matrix (assort, inter)
  THETA_DIAGNOSTICS    : derived quantities, not regression targets (must be left out of the loss in training)
      R0, SAR

x has a fixed shape: incidence (T_FIXED, A), hh_finalsize (HH_VEC_LEN,), so it can be stacked into tensors directly.

================================================================================
[Three engineering upgrades (from 40 sets to 1e4~1e5 sets)]
================================================================================
  1. Several processes in parallel (multiprocessing.Pool)
  2. Output in shards (sharded .npz)
  3. Runs can be resumed (--resume)

[Reproducibility] The population is a fixed input (proposal §3.2): all workers build it from the one population seed given by
master_seed, so a given master_seed makes everything reproducible (no longer uses
os.getpid(), which changed the population from run to run). SeedSequence.spawn gives each sample its own
random stream, so parallel runs never share a stream and can be reproduced exactly.

Examples:
  python generate_training_data.py --n 20000 --workers 16 --shard 2000 \
      --pop 20000 --out ./training_data --seed 20240601
  python generate_training_data.py --merge --out ./training_data
"""

import argparse
import glob
import os
import time

import numpy as np

from epidemic_simulator import (
    build_population, sample_prior, simulate_theta,
    M_WALLINGA, AGE_LABELS, A, T_FIXED, HH_VEC_LEN,
)

# ---- θ record format (see the top of the file)----
THETA_TARGETS_SCALAR = ["beta_c", "beta_h", "alpha", "psi_H",
                        "rho", "delay_mean", "nb_size"]
PSI_M_LEN = 2
THETA_DIAGNOSTICS = ["R0", "SAR"]


# ============================================================================
# worker: each process builds the population once, then generates samples one after another
# ============================================================================

def _worker_init(pop_target, pop_seed_int):
    """Runs once when each worker starts: builds the same fixed population from the shared pop_seed."""
    global _POP, _M0
    rng_pop = np.random.default_rng(pop_seed_int)     # no PID: same population for all workers, reproducible
    age, hh, n_k = build_population(pop_target, rng_pop)
    N_by_age = np.bincount(age, minlength=A)
    _POP = (age, hh, n_k, N_by_age)
    _M0 = M_WALLINGA


def _simulate_one(seed_seq):
    """One sample: takes its own SeedSequence, draws θ, runs simulate, and returns flattened output."""
    rng = np.random.default_rng(seed_seq)
    theta = sample_prior(rng, _M0, _POP[3])
    x = simulate_theta(theta, _POP, _M0, rng)

    tgt_scal = np.array([float(theta[k]) for k in THETA_TARGETS_SCALAR], np.float64)
    qv = np.asarray(theta["q"], np.float64)                # (A,)
    psi_m = np.asarray(theta["psi_M"], np.float64)         # (2,)
    diag = np.array([float(theta[k]) for k in THETA_DIAGNOSTICS], np.float64)

    inc = x["incidence"].astype(np.float32)                # (T_FIXED, A)
    hh = x["hh_finalsize"].astype(np.float32)              # (HH_VEC_LEN,)
    return tgt_scal, qv, psi_m, diag, inc, hh


# ============================================================================
# Generation in shards
# ============================================================================

def _shard_path(out_dir, shard_id):
    return os.path.join(out_dir, f"shard_{shard_id:05d}.npz")


def generate_sharded(n_total, shard_size, pop_target, out_dir, master_seed,
                     workers, resume):
    os.makedirs(out_dir, exist_ok=True)
    n_shards = (n_total + shard_size - 1) // shard_size

    root_ss = np.random.SeedSequence(master_seed)
    all_child = root_ss.spawn(n_total)                       # one independent seed per sample
    pop_seed_int = int(root_ss.generate_state(1)[0])         # fixed population seed (shared by all workers)

    print(f"[plan] n_total={n_total}  shard_size={shard_size}  n_shards={n_shards}")
    print(f"[plan] pop={pop_target}  workers={workers}  seed={master_seed}")
    print(f"[plan] targets_scalar={THETA_TARGETS_SCALAR}")
    print(f"[plan] targets_vector: q(A={A}), psi_M({PSI_M_LEN})   diagnostics={THETA_DIAGNOSTICS}")
    print(f"[plan] out={out_dir}  resume={resume}")

    import multiprocessing as mp
    ctx = mp.get_context("spawn")

    t_start = time.time()
    done = 0

    for shard_id in range(n_shards):
        path = _shard_path(out_dir, shard_id)
        lo = shard_id * shard_size
        hi = min(lo + shard_size, n_total)
        n_local = hi - lo

        if resume and os.path.exists(path):
            print(f"[skip] shard {shard_id} already exists ({n_local} samples), skipped")
            done += n_local
            continue

        seeds_local = all_child[lo:hi]

        tgt_buf = np.empty((n_local, len(THETA_TARGETS_SCALAR)), np.float64)
        q_buf   = np.empty((n_local, A), np.float64)
        psim_buf= np.empty((n_local, PSI_M_LEN), np.float64)
        diag_buf= np.empty((n_local, len(THETA_DIAGNOSTICS)), np.float64)
        inc_buf = np.empty((n_local, T_FIXED, A), np.float32)
        hh_buf  = np.empty((n_local, HH_VEC_LEN), np.float32)

        t0 = time.time()
        with ctx.Pool(processes=workers, initializer=_worker_init,
                      initargs=(pop_target, pop_seed_int)) as pool:
            for i, (tgt, qv, psim, diag, inc, hh) in enumerate(
                    pool.imap(_simulate_one, seeds_local, chunksize=4)):
                tgt_buf[i] = tgt; q_buf[i] = qv; psim_buf[i] = psim
                diag_buf[i] = diag; inc_buf[i] = inc; hh_buf[i] = hh
                if (i + 1) % max(1, n_local // 10) == 0:
                    rate = (i + 1) / (time.time() - t0)
                    print(f"  shard {shard_id}: {i+1}/{n_local}  ({rate:.1f} samp/s)")

        np.savez_compressed(
            path,
            theta_targets_scalar=tgt_buf,
            theta_targets_scalar_names=np.array(THETA_TARGETS_SCALAR),
            q=q_buf,
            psi_M=psim_buf,
            theta_diagnostics=diag_buf,
            theta_diagnostics_names=np.array(THETA_DIAGNOSTICS),
            incidence=inc_buf,
            hh_finalsize=hh_buf,
            age_labels=np.array(AGE_LABELS),
        )
        done += n_local
        dt = time.time() - t0
        print(f"[save] shard {shard_id} -> {path}  "
              f"({n_local} samples, {dt:.1f}s, {n_local/dt:.1f} samp/s)  total {done}/{n_total}")

    total_dt = time.time() - t_start
    print(f"\n[done] {done} samples, total time {total_dt/60:.1f} min, "
          f"mean {done/max(total_dt,1e-9):.1f} samp/s")


# ============================================================================
# Merge the shards (optional)
# ============================================================================

def merge_shards(out_dir):
    paths = sorted(glob.glob(os.path.join(out_dir, "shard_*.npz")))
    if not paths:
        print("No shards found to merge."); return
    keys = ["theta_targets_scalar", "q", "psi_M", "theta_diagnostics",
            "incidence", "hh_finalsize"]
    acc = {k: [] for k in keys}
    for p in paths:
        d = np.load(p, allow_pickle=True)
        for k in keys:
            acc[k].append(d[k])
    merged = {k: np.concatenate(v) for k, v in acc.items()}
    out = os.path.join(out_dir, "training_data.npz")
    np.savez_compressed(
        out,
        theta_targets_scalar_names=np.array(THETA_TARGETS_SCALAR),
        theta_diagnostics_names=np.array(THETA_DIAGNOSTICS),
        age_labels=np.array(AGE_LABELS),
        **merged,
    )
    n = len(merged["theta_targets_scalar"])
    print(f"[merge] {len(paths)} shards -> {out}  {n} samples in total  "
          f"incidence {merged['incidence'].shape}, hh {merged['hh_finalsize'].shape}")


def iter_shards(out_dir):
    """Yields shard by shard in training to save memory. Returns (tgt_scalar, q, psi_M, incidence, hh)."""
    for p in sorted(glob.glob(os.path.join(out_dir, "shard_*.npz"))):
        d = np.load(p, allow_pickle=True)
        yield (d["theta_targets_scalar"], d["q"], d["psi_M"],
               d["incidence"], d["hh_finalsize"])


# ============================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate (θ, x) training data at large scale")
    ap.add_argument("--n", type=int, default=20000, help="total number of samples")
    ap.add_argument("--shard", type=int, default=2000, help="samples per shard")
    ap.add_argument("--pop", type=int, default=20000, help="population size N")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=str, default="./training_data")
    ap.add_argument("--seed", type=int, default=20240601)
    ap.add_argument("--resume", action="store_true", help="skip shards that already exist")
    ap.add_argument("--merge", action="store_true", help="only merge the existing shards, then exit")
    args = ap.parse_args()

    if args.merge:
        merge_shards(args.out)
    else:
        generate_sharded(
            n_total=args.n, shard_size=args.shard, pop_target=args.pop,
            out_dir=args.out, master_seed=args.seed,
            workers=args.workers, resume=args.resume,
        )
