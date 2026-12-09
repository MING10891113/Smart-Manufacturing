"""
Evaluate A*, Dijkstra, DQN and PPO on identical, predefined test scenarios.

Test sets (100 episodes each, fixed seed so every method sees the same tasks):
  A. "fixed"    - base factory layout, start/goal pairs held out from training
                  (unseen starting positions / tasks)
  B. "modified" - 100 modified factory layouts never used in training
                  (machines/shelves moved), random start/goal

Main comparison: A*, Dijkstra, DQN, PPO (DRL agents trained on the base layout).
Ablation: DQN and PPO trained with layout randomisation.

Metrics: success rate, path length (steps) and ratio to optimal, collision count,
energy-consumption proxy (= steps + 0.5 * turns; a simplified indicator, NOT a
measurement of electrical energy), generalisation (set B vs set A),
search effort of the planners (cells expanded) and computation time per task.
"""
from __future__ import annotations

import csv
import json
import os
import time

import numpy as np

from factory_env import (BASE_LAYOUT, FactoryGridEnv, all_task_pairs, perturb_layout,
                         split_task_pairs)
from planners import astar, astar_with_stats, dijkstra_with_stats, path_to_actions

HERE = os.path.dirname(os.path.abspath(__file__))
N_EPISODES = 100
TURN_WEIGHT = 0.5

MAIN = ["A*", "Dijkstra", "DQN", "PPO"]
ABLATION = ["DQN (layout-randomised)", "PPO (layout-randomised)"]
RL_MODELS = {"DQN": ("dqn_fixed", "dqn"), "PPO": ("ppo_fixed", "ppo"),
             "DQN (layout-randomised)": ("dqn_random", "dqn"),
             "PPO (layout-randomised)": ("ppo_random", "ppo")}


def build_test_sets(seed: int = 2026):
    rng = np.random.default_rng(seed)
    _, held_out = split_task_pairs()
    fixed = [{"layout": BASE_LAYOUT, "start": s, "goal": g}
             for s, g in (held_out[i] for i in rng.choice(len(held_out), N_EPISODES, replace=False))]

    modified = []
    while len(modified) < N_EPISODES:
        lay = perturb_layout(BASE_LAYOUT, rng)
        pairs = all_task_pairs(lay)
        s, g = pairs[int(rng.integers(len(pairs)))]
        modified.append({"layout": lay, "start": s, "goal": g})
    return {"fixed": fixed, "modified": modified}


def count_turns(path):
    moves = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]) if a != b]
    return sum(1 for m1, m2 in zip(moves, moves[1:]) if m1 != m2)


class PlannerPolicy:
    """Plans once at the start of the episode, then follows the path."""

    def __init__(self, search_fn):
        self.search_fn = search_fn
        self.actions, self.expanded = [], 0

    def start(self, env):
        path, self.expanded = self.search_fn(env.layout, env.pos, env.goal)
        self.actions = path_to_actions(path) if path else [0]

    def __call__(self, obs, env):
        return self.actions[min(env.steps, len(self.actions) - 1)]


class RLPolicy:
    def __init__(self, model):
        self.model = model
        self.expanded = None

    def start(self, env):
        pass

    def __call__(self, obs, env):
        a, _ = self.model.predict(obs, deterministic=True)
        return int(a)


def run_episode(env: FactoryGridEnv, task, policy):
    obs, _ = env.reset(options=task)
    t0 = time.perf_counter()
    policy.start(env)
    compute = time.perf_counter() - t0
    path, collisions, done, term = [env.pos], 0, False, False
    while not done:
        t0 = time.perf_counter()
        a = policy(obs, env)
        compute += time.perf_counter() - t0
        obs, r, term, trunc, info = env.step(a)
        collisions += int(info["collided"])
        path.append(env.pos)
        done = term or trunc
    turns = count_turns(path)
    return {
        "success": bool(term), "steps": env.steps, "collisions": collisions, "turns": turns,
        "energy_proxy": env.steps + TURN_WEIGHT * turns,
        "compute_ms": compute * 1000, "expanded": policy.expanded,
        "path": [list(p) for p in path],
    }


def summarise(rows, optimal):
    succ_idx = [i for i, r in enumerate(rows) if r["success"]]
    out = {
        "success_rate": len(succ_idx) / len(rows),
        "mean_collisions": float(np.mean([r["collisions"] for r in rows])),
        "episodes_with_collision": int(sum(r["collisions"] > 0 for r in rows)),
        "mean_compute_ms": float(np.mean([r["compute_ms"] for r in rows])),
        "mean_compute_ms_per_step": float(np.mean([r["compute_ms"] / max(r["steps"], 1) for r in rows])),
    }
    if rows[0]["expanded"] is not None:
        out["mean_cells_expanded"] = float(np.mean([r["expanded"] for r in rows]))
    if succ_idx:
        out["mean_steps_success"] = float(np.mean([rows[i]["steps"] for i in succ_idx]))
        out["path_length_ratio"] = float(np.mean([rows[i]["steps"] / optimal[i] for i in succ_idx]))
        out["optimal_path_rate"] = float(np.mean([rows[i]["steps"] == optimal[i] for i in succ_idx]))
    return out


def main():
    from stable_baselines3 import DQN, PPO
    algos = {"dqn": DQN, "ppo": PPO}

    tests = build_test_sets()
    methods = {"A*": (PlannerPolicy(astar_with_stats), "global"),
               "Dijkstra": (PlannerPolicy(dijkstra_with_stats), "global")}
    for label, (tag, algo) in RL_MODELS.items():
        p = os.path.join(HERE, "models", f"{tag}.zip")
        if os.path.exists(p):
            cfg = json.load(open(os.path.join(HERE, "results", f"{tag}_training.json")))
            model = algos[algo].load(p, device="cpu")
            methods[label] = (RLPolicy(model), cfg.get("obs_type", "global"))

    results, summary = {}, {}
    for set_name, tasks in tests.items():
        results[set_name], summary[set_name] = {}, {}
        optimal = [len(astar(t["layout"], t["start"], t["goal"])) - 1 for t in tasks]
        for m_name, (policy, obs_type) in methods.items():
            env = FactoryGridEnv(layout_mode="fixed", obs_type=obs_type)
            rows = [run_episode(env, t, policy) for t in tasks]
            results[set_name][m_name] = rows
            summary[set_name][m_name] = summarise(rows, optimal)
            s = summary[set_name][m_name]
            print(f"[{set_name:8s}] {m_name:24s} success {s['success_rate']:6.1%} | "
                  f"path ratio {s.get('path_length_ratio', float('nan')):.3f} | "
                  f"collisions/ep {s['mean_collisions']:.2f} | compute {s['mean_compute_ms']:.2f} ms"
                  + (f" | expanded {s['mean_cells_expanded']:.1f}" if "mean_cells_expanded" in s else ""))
        # Fair efficiency comparison: only episodes that EVERY main method solved.
        main_present = [m for m in MAIN if m in methods]
        common = [i for i in range(len(tasks)) if all(results[set_name][m][i]["success"] for m in main_present)]
        for m_name in methods:
            rows = results[set_name][m_name]
            sel = [i for i in common if rows[i]["success"]]
            summary[set_name][m_name]["n_common_success"] = len(common)
            if sel:
                summary[set_name][m_name]["mean_energy_proxy_common"] = float(np.mean([rows[i]["energy_proxy"] for i in sel]))
                summary[set_name][m_name]["mean_steps_common"] = float(np.mean([rows[i]["steps"] for i in sel]))
                summary[set_name][m_name]["mean_turns_common"] = float(np.mean([rows[i]["turns"] for i in sel]))

    # Modified layouts: did the layout change block the route the agents learned?
    affected = []
    for t in tests["modified"]:
        s, g, lay = tuple(t["start"]), tuple(t["goal"]), t["layout"]
        if BASE_LAYOUT[s] or BASE_LAYOUT[g]:
            affected.append(True)
            continue
        base_path = astar(BASE_LAYOUT, s, g)
        affected.append(any(lay[c] for c in base_path) or len(astar(lay, s, g)) != len(base_path))
    affected = np.array(affected)
    summary["modified_breakdown"] = {"n_route_affected": int(affected.sum()),
                                     "n_route_unaffected": int((~affected).sum())}
    for m_name, rows in results["modified"].items():
        sc = np.array([r["success"] for r in rows])
        summary["modified_breakdown"][m_name] = {"success_route_affected": float(sc[affected].mean()),
                                                 "success_route_unaffected": float(sc[~affected].mean())}
        print(f"[modified] {m_name:24s} success if route affected {sc[affected].mean():6.1%} | "
              f"unaffected {sc[~affected].mean():6.1%}")

    # How do the DRL agents fail?
    summary["failure_modes"] = {}
    for set_name in tests:
        for m_name, rows in results[set_name].items():
            kinds = {}
            for r in rows:
                if not r["success"]:
                    n = len({tuple(p) for p in r["path"][-10:]})
                    k = "stuck in place" if n == 1 else ("2-cell oscillation" if n == 2 else "longer loop")
                    kinds[k] = kinds.get(k, 0) + 1
            if kinds:
                summary["failure_modes"].setdefault(m_name, {})[set_name] = kinds

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(HERE, "results", "episodes.json"), "w") as f:
        json.dump({"tests": {k: [{"layout": t["layout"].astype(int).tolist(),
                                  "start": list(t["start"]), "goal": list(t["goal"])} for t in v]
                             for k, v in tests.items()},
                   "results": results}, f)
    with open(os.path.join(HERE, "results", "episodes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_set", "episode", "method", "start", "goal", "success", "steps", "optimal_steps",
                    "collisions", "turns", "energy_proxy", "cells_expanded", "compute_ms"])
        for set_name, by_m in results.items():
            optimal = [len(astar(t["layout"], t["start"], t["goal"])) - 1 for t in tests[set_name]]
            for m_name, rows in by_m.items():
                for i, r in enumerate(rows):
                    t = tests[set_name][i]
                    w.writerow([set_name, i, m_name, tuple(t["start"]), tuple(t["goal"]), int(r["success"]),
                                r["steps"], optimal[i], r["collisions"], r["turns"], r["energy_proxy"],
                                "" if r["expanded"] is None else r["expanded"], round(r["compute_ms"], 4)])
    print("Saved results/summary.json, results/episodes.json, results/episodes.csv")


if __name__ == "__main__":
    main()
