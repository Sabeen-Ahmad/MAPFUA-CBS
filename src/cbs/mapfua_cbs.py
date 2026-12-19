"""
MAPFUA extensions on top of @atb033's Conflict-Based Search (cbs.py).

Implements the three unassigned-agent policies evaluated in:
  Felner & Stern (AAAI-26), "Multi-Agent Path Finding with Unassigned Agents (MAPFUA)"
    1. static         : Unassigned agents are treated as immovable static obstacles.
    2. classic_return : Unassigned agents must return to their start location (goal = start).
    3. cbs_ro         : Unassigned agents have no target and may end at any free cell.
"""

import argparse
import heapq
import os
import sys
import time
from copy import deepcopy
from math import fabs

import yaml

# Allow importing cbs.py cleanly whether run from repo root, src/, or src/cbs/
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from cbs import (  # noqa: E402
    Constraints,
    Environment,
    HighLevelNode,
    Location,
    State,
)


class MAPFUAAStar:
    """Space-time A* low-level planner supporting assigned and unassigned agents."""

    def __init__(self, env):
        self.env = env

    @staticmethod
    def reconstruct_path(came_from, current):
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        return path[::-1]

    def search(self, agent_name):
        initial_state = self.env.agent_dict[agent_name]["start"]
        max_time = self.env.max_search_time(agent_name)

        # Tie-break heap entries by (f, -g, id_counter, state) so earlier goal arrivals win cleanly
        counter = 0
        open_heap = []
        h0 = self.env.admissible_heuristic(initial_state, agent_name)
        heapq.heappush(open_heap, (h0, 0, counter, initial_state))

        came_from = {}
        g_score = {initial_state: 0}
        closed_set = set()

        while open_heap:
            _, _, _, current = heapq.heappop(open_heap)
            if current in closed_set:
                continue

            if self.env.is_at_goal(current, agent_name):
                return self.reconstruct_path(came_from, current)

            closed_set.add(current)

            if current.time >= max_time:
                continue

            for neighbor in self.env.get_neighbors(current):
                if neighbor in closed_set:
                    continue

                is_move = neighbor.location != current.location
                step_cost = self.env.action_cost(is_move)
                tentative_g = g_score[current] + step_cost
                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f = tentative_g + self.env.admissible_heuristic(neighbor, agent_name)
                    counter += 1
                    heapq.heappush(open_heap, (f, -tentative_g, counter, neighbor))

        return False


class MAPFUAEnvironment(Environment):
    """
    CBS Environment adapted for MAPFUA policies:
      - 'static'         : unassigned starts become static obstacles
      - 'classic_return' : unassigned agents get goal = start
      - 'cbs_ro'         : unassigned agents get goal = None (any safe cell)
    """

    VALID_POLICIES = ("static", "classic_return", "cbs_ro")
    VALID_OBJECTIVES = ("sst_fuel", "sst_only", "fuel_sst")

    def __init__(self, dimension, agents, obstacles, policy="cbs_ro", objective="sst_fuel"):
        if policy not in self.VALID_POLICIES:
            raise ValueError(f"Unknown policy '{policy}'. Expected one of {self.VALID_POLICIES}")
        if objective not in self.VALID_OBJECTIVES:
            raise ValueError(f"Unknown objective '{objective}'. Expected one of {self.VALID_OBJECTIVES}")

        self.policy = policy
        self.objective = objective
        obstacles_set = set(tuple(o) for o in obstacles)
        filtered_agents = []

        for agent in agents:
            is_assigned = agent.get("assigned", agent.get("goal") is not None)
            if policy == "static" and not is_assigned:
                obstacles_set.add((agent["start"][0], agent["start"][1]))
            else:
                filtered_agents.append(agent)

        super().__init__(dimension, filtered_agents, obstacles_set)
        self.a_star = MAPFUAAStar(self)

    def make_agent_dict(self):
        for agent in self.agents:
            start_state = State(0, Location(agent["start"][0], agent["start"][1]))
            is_assigned = agent.get("assigned", agent.get("goal") is not None)

            if is_assigned:
                goal_state = State(0, Location(agent["goal"][0], agent["goal"][1]))
            elif self.policy == "classic_return":
                goal_state = State(0, Location(agent["start"][0], agent["start"][1]))
            else:  # cbs_ro: unassigned agents have no fixed target
                goal_state = None

            self.agent_dict[agent["name"]] = {
                "start": start_state,
                "goal": goal_state,
                "assigned": is_assigned,
            }

    def max_search_time(self, agent_name):
        """Safe upper bound on search horizon so impossible instances terminate fast."""
        max_vc = max((vc.time for vc in self.constraints.vertex_constraints), default=0)
        max_ec = max((ec.time for ec in self.constraints.edge_constraints), default=0)
        grid_cells = self.dimension[0] * self.dimension[1]
        return max(max_vc, max_ec) + grid_cells + 5

    def _has_future_vertex_constraint(self, state):
        """True if a vertex constraint prevents stopping forever at state.location."""
        for vc in self.constraints.vertex_constraints:
            if vc.location == state.location and vc.time >= state.time:
                return True
        return False

    def admissible_heuristic(self, state, agent_name):
        goal = self.agent_dict[agent_name]["goal"]
        if goal is None:
            return 0
        return fabs(state.location.x - goal.location.x) + fabs(state.location.y - goal.location.y)

    def is_at_goal(self, state, agent_name):
        if self._has_future_vertex_constraint(state):
            return False
        goal_state = self.agent_dict[agent_name]["goal"]
        if goal_state is None:
            return True
        return state.is_equal_except_time(goal_state)

    def compute_single_agent(self, agent_name):
        self.constraints = self.constraint_dict.setdefault(agent_name, Constraints())
        return self.a_star.search(agent_name)

    def action_cost(self, is_move):
        """Low-level step cost: 1 per timestep for SST, or 1 per move (+tiny time tie-break) for Fuel."""
        if self.objective == "fuel_sst":
            return 1.0 if is_move else 1e-5
        return 1

    def compute_solution_cost(self, solution):
        """
        High-level CBS cost tuple according to self.objective:
          - 'sst_fuel': minimize (SST, Fuel)
          - 'sst_only': minimize (SST, 0) -- no tie-break on Fuel
          - 'fuel_sst': minimize (Fuel, SST)
        """
        sst = 0
        fuel = 0
        for agent_name, path in solution.items():
            if self.agent_dict[agent_name]["assigned"]:
                sst += len(path) - 1
            for i in range(1, len(path)):
                if path[i].location != path[i - 1].location:
                    fuel += 1
        if self.objective == "sst_only":
            return (sst, 0)
        if self.objective == "fuel_sst":
            return (fuel, sst)
        return (sst, fuel)


class MAPFUACBS:
    """High-level Conflict-Based Search solver with timeout & single-agent replanning."""

    def __init__(self, environment, time_limit=60.0, focal_w=1.0):
        self.env = environment
        self.time_limit = time_limit
        self.focal_w = focal_w
        self.nodes_expanded = 0
        self.nodes_generated = 0

    def search(self):
        start_time = time.perf_counter()

        start = HighLevelNode()
        start.constraint_dict = {agent: Constraints() for agent in self.env.agent_dict}

        # Fast soundness check: two agents with identical fixed goals can never terminate conflict-free
        fixed_goals = [
            (info["goal"].location.x, info["goal"].location.y)
            for info in self.env.agent_dict.values()
            if info["goal"] is not None
        ]
        if len(fixed_goals) != len(set(fixed_goals)):
            return None, self._stats(False, start_time, None)

        self.env.constraint_dict = start.constraint_dict
        start.solution = self.env.compute_solution()
        if not start.solution:
            return None, self._stats(False, start_time, None)

        start.cost = self.env.compute_solution_cost(start.solution)

        counter = 0
        open_heap = []
        heapq.heappush(open_heap, (start.cost, counter, start))
        self.nodes_generated = 1

        while open_heap:
            if (time.perf_counter() - start_time) > self.time_limit:
                return None, self._stats(False, start_time, None, timed_out=True)

            if self.focal_w > 1.0:
                min_cost = open_heap[0][0]
                bound = (
                    tuple(self.focal_w * x for x in min_cost)
                    if isinstance(min_cost, tuple)
                    else self.focal_w * min_cost
                )
                focal_idx = 0
                best_conflicts = None
                for idx, (c, _, cand) in enumerate(open_heap):
                    if c > bound:
                        continue
                    # Count conflicts up to a small cap to pick the cleanest node in focal
                    n_conf = 0
                    sol = cand.solution
                    agents = list(sol.keys())
                    for i in range(len(agents)):
                        for j in range(i + 1, len(agents)):
                            if self.env.get_first_conflict({agents[i]: sol[agents[i]], agents[j]: sol[agents[j]]}):
                                n_conf += 1
                    if best_conflicts is None or n_conf < best_conflicts:
                        best_conflicts = n_conf
                        focal_idx = idx
                        if n_conf == 0:
                            break
                _, _, node = open_heap.pop(focal_idx)
                heapq.heapify(open_heap)
            else:
                _, _, node = heapq.heappop(open_heap)
            self.nodes_expanded += 1

            conflict = self.env.get_first_conflict(node.solution)
            if not conflict:
                return self.generate_plan(node.solution), self._stats(True, start_time, node.solution)

            constraint_dict = self.env.create_constraints_from_conflict(conflict)
            for agent, new_constraint in constraint_dict.items():
                child = HighLevelNode()
                # Copy constraint map shallowly and clone only the constrained agent's sets
                child.constraint_dict = dict(node.constraint_dict)
                updated = Constraints()
                updated.vertex_constraints = set(node.constraint_dict[agent].vertex_constraints)
                updated.edge_constraints = set(node.constraint_dict[agent].edge_constraints)
                updated.add_constraint(new_constraint)
                child.constraint_dict[agent] = updated
                child.solution = dict(node.solution)

                self.env.constraint_dict = child.constraint_dict
                new_path = self.env.compute_single_agent(agent)
                if not new_path:
                    continue

                child.solution[agent] = new_path
                child.cost = self.env.compute_solution_cost(child.solution)
                counter += 1
                self.nodes_generated += 1
                heapq.heappush(open_heap, (child.cost, counter, child))

        return None, self._stats(False, start_time, None)

    @staticmethod
    def generate_plan(solution):
        return {
            agent: [{"t": s.time, "x": s.location.x, "y": s.location.y} for s in path]
            for agent, path in solution.items()
        }

    def _stats(self, solved, start_time, solution, timed_out=False):
        elapsed = time.perf_counter() - start_time
        stats = {
            "policy": self.env.policy,
            "solved": solved,
            "timed_out": timed_out,
            "runtime_sec": round(elapsed, 6),
            "nodes_expanded": self.nodes_expanded,
            "nodes_generated": self.nodes_generated,
            "sst": None,
            "makespan": None,
            "fuel": None,
            "nua": None,
        }
        if not solved or solution is None:
            return stats

        sst = 0
        makespan = 0
        fuel = 0
        nua = 0

        for agent_name, path in solution.items():
            is_assigned = self.env.agent_dict[agent_name]["assigned"]
            steps = len(path) - 1
            moves = sum(1 for i in range(1, len(path)) if path[i].location != path[i - 1].location)

            fuel += moves
            if is_assigned:
                sst += steps
                makespan = max(makespan, steps)
            elif moves > 0:
                nua += 1

        stats.update({"sst": sst, "makespan": makespan, "fuel": fuel, "nua": nua})
        return stats


def run_instance(param, policy="cbs_ro", objective="sst_fuel", time_limit=60.0, focal_w=1.0):
    dimension = param["map"]["dimensions"]
    obstacles = param["map"].get("obstacles") or []
    agents = param["agents"]
    env = MAPFUAEnvironment(dimension, agents, obstacles, policy=policy, objective=objective)
    solver = MAPFUACBS(env, time_limit=time_limit, focal_w=focal_w)
    return solver.search()


def main():
    parser = argparse.ArgumentParser(description="Run MAPFUA CBS policies on a YAML instance.")
    parser.add_argument("param", help="Input YAML file describing map and agents")
    parser.add_argument("--policy", choices=MAPFUAEnvironment.VALID_POLICIES, default="cbs_ro")
    parser.add_argument("--objective", choices=MAPFUAEnvironment.VALID_OBJECTIVES, default="sst_fuel")
    parser.add_argument("--all", action="store_true", help="Compare all 3 policies side by side")
    parser.add_argument("--output", help="Optional output YAML path for the schedule")
    parser.add_argument("--time-limit", type=float, default=60.0)
    args = parser.parse_args()

    with open(args.param, "r") as f:
        param = yaml.load(f, Loader=yaml.FullLoader)

    policies = MAPFUAEnvironment.VALID_POLICIES if args.all else (args.policy,)
    for policy in policies:
        plan, stats = run_instance(param, policy=policy, objective=args.objective, time_limit=args.time_limit)
        print(
            f"[{policy:14s}] solved={str(stats['solved']):5s} | "
            f"SST={stats['sst']} | Fuel={stats['fuel']} | NUA={stats['nua']} | "
            f"Time={stats['runtime_sec']:.4f}s | HL_exp={stats['nodes_expanded']}"
        )
        if plan and not args.all:
            for agent, path in plan.items():
                coords = [(p["x"], p["y"]) for p in path]
                print(f"  {agent}: {coords}")
            if args.output:
                with open(args.output, "w") as out_f:
                    yaml.dump({"schedule": plan, "stats": stats}, out_f)


if __name__ == "__main__":
    main()
