"""
Reproducible MAPFUA benchmark suite for CS-860 experiments & ablations.

Runs:
  1. density_sweep       : Sparse-to-dense ALR sweep on random grids & warehouse grids
  2. unassigned_sweep    : Fixed total agents, varying unassigned count (cf. Felner & Stern Fig. 3)
  3. objective_ablation  : Compare cbs_ro objectives ('sst_only', 'sst_fuel', 'fuel_sst')

Saves raw per-instance rows to results/experiments.csv, aggregated stats to
results/summary.csv, and illustrative failure cases to data/cases/*.yaml.
"""

import argparse
import os
import random
import sys
from collections import deque

import pandas as pd
import yaml
from tqdm import tqdm

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
CBS_DIR = os.path.join(CURRENT_DIR, "cbs")
if CBS_DIR not in sys.path:
    sys.path.insert(0, CBS_DIR)

from mapfua_cbs import MAPFUAEnvironment, run_instance  # noqa: E402
from movingai_loader import load_movingai_map  # noqa: E402


MOVINGAI_DIR = os.path.join(os.path.dirname(CURRENT_DIR), "data", "maps")
MOVINGAI_CROPS = {
    "movingai_wh_1wide": ("warehouse-10-20-10-2-1.map", (25, 1, 13, 7)),
    "movingai_wh_2wide": ("warehouse-10-20-10-2-2.map", (25, 1, 13, 6)),
}
_MAP_CACHE = {}


def is_connected(width, height, obstacles):
    """Verify all non-obstacle cells form a single connected component."""
    obs = set(obstacles)
    free = [(x, y) for x in range(width) for y in range(height) if (x, y) not in obs]
    if not free:
        return False

    seen = {free[0]}
    q = deque([free[0]])
    while q:
        x, y = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (x + dx, y + dy)
            if 0 <= nxt[0] < width and 0 <= nxt[1] < height and nxt not in obs and nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return len(seen) == len(free)


def generate_map(map_type, seed):
    """Generate deterministic (dimensions, obstacles, free_cells) for a map type."""
    if map_type in MOVINGAI_CROPS:
        if map_type not in _MAP_CACHE:
            fname, crop = MOVINGAI_CROPS[map_type]
            _MAP_CACHE[map_type] = load_movingai_map(os.path.join(MOVINGAI_DIR, fname), crop=crop)
        return _MAP_CACHE[map_type]

    rng = random.Random(seed)
    if map_type == "random_6x6":
        w, h, n_obs = 6, 6, 4  # 32 free cells
        all_cells = [(x, y) for x in range(w) for y in range(h)]
        while True:
            obs = sorted(rng.sample(all_cells, n_obs))
            if is_connected(w, h, obs):
                break
    else:
        raise ValueError(f"Unknown map_type: {map_type}")

    obs_set = set(obs)
    free = [(x, y) for x in range(w) for y in range(h) if (x, y) not in obs_set]
    return [w, h], obs, free


def generate_instance(map_type, n_assigned, n_unassigned, seed):
    """Create a MAPFUA YAML-compatible dict with distinct starts and distinct assigned goals."""
    dims, obs, free = generate_map(map_type, seed)
    total = n_assigned + n_unassigned
    if total > len(free):
        raise ValueError(f"Too many agents ({total}) for {len(free)} free cells")

    rng = random.Random(seed + 10007)
    starts = rng.sample(free, total)
    goals = rng.sample(free, n_assigned)

    agents = []
    for i in range(n_assigned):
        agents.append({
            "name": f"agent{i}",
            "start": [starts[i][0], starts[i][1]],
            "goal": [goals[i][0], goals[i][1]],
            "assigned": True,
        })
    for j in range(n_unassigned):
        idx = n_assigned + j
        agents.append({
            "name": f"unassigned{j}",
            "start": [starts[idx][0], starts[idx][1]],
            "assigned": False,
        })

    return {
        "agents": agents,
        "map": {
            "dimensions": dims,
            "obstacles": [[x, y] for (x, y) in obs],
        },
    }, len(free)


def save_case_yaml(instance, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(instance, f, sort_keys=False)


def build_jobs(quick=False, base_seed=42):
    """Build deterministic list of benchmark jobs."""
    seeds_dense = range(base_seed, base_seed + (3 if quick else 10))
    seeds_unassigned = range(base_seed + 100, base_seed + 100 + (3 if quick else 10))
    seeds_ablation = range(base_seed + 200, base_seed + 200 + (3 if quick else 10))

    jobs = []

    # 1a. Density (ALR) sweep on random 6x6 grid (32 free cells -> ALR 0.125 to 0.563)
    counts_random = [4, 8, 12, 16] if quick else [4, 8, 12, 16, 18]
    for total in counts_random:
        n_a = total // 2
        n_u = total - n_a
        for seed in seeds_dense:
            for policy in MAPFUAEnvironment.VALID_POLICIES:
                jobs.append(("density_sweep", "random_6x6", n_a, n_u, seed, policy, "sst_fuel"))

    # 1b. Density sweep on MovingAI 1-wide & 2-wide warehouse bays
    counts_wh1 = [4, 6, 8] if quick else [4, 6, 8, 10]
    for total in counts_wh1:
        n_a = total // 2
        n_u = total - n_a
        for seed in seeds_dense:
            for policy in MAPFUAEnvironment.VALID_POLICIES:
                jobs.append(("density_sweep", "movingai_wh_1wide", n_a, n_u, seed, policy, "sst_fuel"))

    counts_wh2 = [4, 8, 12] if quick else [4, 8, 12, 16, 20]
    for total in counts_wh2:
        n_a = total // 2
        n_u = total - n_a
        for seed in seeds_dense:
            for policy in MAPFUAEnvironment.VALID_POLICIES:
                jobs.append(("density_sweep", "movingai_wh_2wide", n_a, n_u, seed, policy, "sst_fuel"))

    # 2. Unassigned count sweep on MovingAI 2-wide warehouse bay (fixed 12 agents)
    unassigned_list = [0, 6, 9] if quick else [0, 3, 6, 9]
    for n_u in unassigned_list:
        n_a = 12 - n_u
        for seed in seeds_unassigned:
            for policy in MAPFUAEnvironment.VALID_POLICIES:
                jobs.append(("unassigned_sweep", "movingai_wh_2wide", n_a, n_u, seed, policy, "sst_fuel"))

    # 3. Objective ablation on MovingAI 2-wide warehouse bay (6 assigned + 6 unassigned)
    for seed in seeds_ablation:
        for obj in MAPFUAEnvironment.VALID_OBJECTIVES:
            jobs.append(("objective_ablation", "movingai_wh_2wide", 6, 6, seed, "cbs_ro", obj))

    return jobs


def main():
    parser = argparse.ArgumentParser(description="Run MAPFUA benchmark experiments.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (3 seeds)")
    parser.add_argument("--time-limit", type=float, default=5.0, help="Per-instance CBS timeout (sec)")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    jobs = build_jobs(quick=args.quick, base_seed=args.base_seed)
    rows = []
    instance_cache = {}
    saved_cases = {"static_fail": False, "classic_fail": False, "cbsro_timeout": False}

    for exp, map_type, n_a, n_u, seed, policy, obj in tqdm(jobs, desc="MAPFUA Benchmarks"):
        key = (map_type, n_a, n_u, seed)
        if key not in instance_cache:
            instance_cache[key] = generate_instance(map_type, n_a, n_u, seed)
        inst, free_cells = instance_cache[key]

        _, stats = run_instance(inst, policy=policy, objective=obj, time_limit=args.time_limit)
        alr = round((n_a + n_u) / free_cells, 3)

        rows.append({
            "experiment": exp,
            "map_type": map_type,
            "seed": seed,
            "free_cells": free_cells,
            "n_assigned": n_a,
            "n_unassigned": n_u,
            "total_agents": n_a + n_u,
            "alr": alr,
            "policy": policy,
            "objective": obj,
            "solved": int(stats["solved"]),
            "timed_out": int(stats["timed_out"]),
            "sst": stats["sst"],
            "makespan": stats["makespan"],
            "fuel": stats["fuel"],
            "nua": stats["nua"],
            "runtime_sec": stats["runtime_sec"],
            "nodes_expanded": stats["nodes_expanded"],
        })

    df = pd.DataFrame(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    raw_path = os.path.join(args.out_dir, "experiments.csv")
    df.to_csv(raw_path, index=False)

    # Save illustrative failure cases for error analysis
    grouped_keys = df[df["objective"] == "sst_fuel"].groupby(
        ["map_type", "n_assigned", "n_unassigned", "seed"]
    )
    for (map_type, n_a, n_u, seed), grp in grouped_keys:
        by_pol = grp.set_index("policy")["solved"].to_dict()
        by_to = grp.set_index("policy")["timed_out"].to_dict()
        inst, _ = instance_cache[(map_type, n_a, n_u, seed)]

        if not saved_cases["static_fail"] and by_pol.get("static") == 0 and by_pol.get("cbs_ro") == 1:
            save_case_yaml(inst, os.path.join("data", "cases", "static_fail_cbsro_ok.yaml"))
            saved_cases["static_fail"] = True
        if not saved_cases["classic_fail"] and by_pol.get("classic_return") == 0 and by_pol.get("cbs_ro") == 1:
            save_case_yaml(inst, os.path.join("data", "cases", "classic_fail_cbsro_ok.yaml"))
            saved_cases["classic_fail"] = True
        if not saved_cases["cbsro_timeout"] and by_to.get("cbs_ro") == 1:
            save_case_yaml(inst, os.path.join("data", "cases", "cbsro_timeout.yaml"))
            saved_cases["cbsro_timeout"] = True

    # Print and save aggregated summary
    summary = (
        df.groupby(["experiment", "map_type", "alr", "n_assigned", "n_unassigned", "policy", "objective"], as_index=False)
        .agg(
            runs=("solved", "count"),
            coverage_pct=("solved", lambda s: round(100.0 * s.mean(), 1)),
            timeout_pct=("timed_out", lambda s: round(100.0 * s.mean(), 1)),
            avg_sst=("sst", "mean"),
            avg_fuel=("fuel", "mean"),
            avg_nua=("nua", "mean"),
            avg_runtime_sec=("runtime_sec", "mean"),
            avg_hl_nodes=("nodes_expanded", "mean"),
        )
        .round(3)
    )
    summary_path = os.path.join(args.out_dir, "summary.csv")
    summary.to_csv(summary_path, index=False)

    print(f"\nSaved raw results to {raw_path} ({len(df)} rows)")
    print(f"Saved summary to {summary_path}\n")
    print(summary.to_string(index=False))
    print("\nSaved error-analysis cases:", {k: v for k, v in saved_cases.items() if v})


if __name__ == "__main__":
    main()
