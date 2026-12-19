"""Scaling test for MAPFUA CBS-RO on MovingAI 2-wide warehouse bay."""

import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CURRENT_DIR)
sys.path.insert(0, os.path.join(CURRENT_DIR, "cbs"))

from run_experiments import generate_instance  # noqa: E402
from mapfua_cbs import run_instance  # noqa: E402


def main():
    map_type = "movingai_wh_2wide"
    seeds = [42, 43, 44, 45, 46]
    time_limit = 30.0

    print(f"Running cbs_ro scaling test on {map_type} (time_limit={time_limit}s, seeds={len(seeds)})")
    print("-" * 75)

    for n in [6, 7, 8]:
        for label, fw in [("cbs_ro (exact)", 1.0), ("ecbs_ro (w=1.5)", 1.5)]:
            solved = 0
            timeouts = 0
            runtimes = []
            nodes = []

            for seed in seeds:
                inst, _ = generate_instance(map_type, n, n, seed)
                _, stats = run_instance(
                    inst, policy="cbs_ro", objective="sst_fuel", time_limit=time_limit, focal_w=fw
                )
                solved += int(bool(stats.get("solved")))
                timeouts += int(bool(stats.get("timed_out")))
                runtimes.append(round(stats.get("runtime_sec", 0.0), 3))
                nodes.append(stats.get("nodes_expanded", 0))

            print(
                f"agents={2 * n:2d} ({n}+{n}) | {label:15s} | solved={solved}/{len(seeds)} | "
                f"timeouts={timeouts}/{len(seeds)} | runtimes={runtimes} | nodes={nodes}"
            )


if __name__ == "__main__":
    main()
