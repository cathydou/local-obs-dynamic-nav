"""Headless Step-10 engineering evaluation in MiniGrid.

Compares local occupancy update and replanning with the original
static-map follower. Level-5 environments are not used.
"""

import csv
import os
from collections import defaultdict

import numpy as np

from external_nav_adapter import ExternalNavAdapter
from external_nav_eval_config import (
    EXTERNAL_EVAL_EPISODE_LOG,
    EXTERNAL_EVAL_EPISODES,
    EXTERNAL_EVAL_GOAL,
    EXTERNAL_EVAL_MAX_GRID_STEPS,
    EXTERNAL_EVAL_METHODS,
    EXTERNAL_EVAL_MODULE_METHOD,
    EXTERNAL_EVAL_ORIGINAL_METHOD,
    EXTERNAL_EVAL_RESULTS_DIR,
    EXTERNAL_EVAL_SCENARIOS,
    EXTERNAL_EVAL_SEEDS,
    EXTERNAL_EVAL_START,
    EXTERNAL_EVAL_SUMMARY_LOG,
    require_external_eval_protocol_frozen,
)
from external_nav_interface import require_external_nav_interface_frozen
from minigrid_external_system import MiniGridExternalSystem
from static_prior_map_follower import StaticPriorMapFollower


def _mean(values):
    values = [value for value in values if value != ""]
    if not values:
        return ""
    return float(np.mean(values))


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_eval_episode(method, scenario, seed, episode):
    require_external_eval_protocol_frozen()
    require_external_nav_interface_frozen()
    system = MiniGridExternalSystem()
    observation = system.reset(seed=seed)
    if system.pose_xy() != EXTERNAL_EVAL_START or system.goal_xy() != EXTERNAL_EVAL_GOAL:
        system.close()
        raise RuntimeError("External evaluation start or goal does not match the frozen protocol")

    adapter = None
    original = None
    if method == EXTERNAL_EVAL_MODULE_METHOD:
        adapter = ExternalNavAdapter(system.height, system.width)
        adapter.reset_memory()
        adapter.set_goal_xy(system.goal_xy())
    elif method == EXTERNAL_EVAL_ORIGINAL_METHOD:
        original = StaticPriorMapFollower(
            system.snapshot_prior_map(),
            system.pose_xy(),
            system.goal_xy(),
        )
    else:
        system.close()
        raise ValueError(f"Unknown external evaluation method: {method}")

    last_action = None
    blocked = False
    block_step = None
    arrived = False
    collisions_after_event = 0
    grid_steps = 0
    manual_map_update_needed = 0

    try:
        for _ in range(EXTERNAL_EVAL_MAX_GRID_STEPS):
            if method == EXTERNAL_EVAL_MODULE_METHOD:
                command = adapter.step(observation, last_action)
            else:
                command = original.step(observation)

            if system.reached_goal():
                arrived = True
                break
            if command["action"] is None:
                if method == EXTERNAL_EVAL_ORIGINAL_METHOD:
                    manual_map_update_needed = original.manual_map_update_needed
                break

            previous = system.pose_xy()
            observation = system.execute_chassis_actions(command["chassis_actions"])
            last_action = command["action"]
            grid_steps += 1
            moved = system.pose_xy() != previous
            if blocked and not moved:
                collisions_after_event += 1
            if method == EXTERNAL_EVAL_ORIGINAL_METHOD and not moved:
                original.note_failed_move()
                manual_map_update_needed = 1
                break

            if not blocked and system.pose_xy() == tuple(scenario["block_after_pose"]):
                observation = system.block_corridor(scenario["block_xy"])
                blocked = True
                block_step = grid_steps

            if system.reached_goal():
                arrived = True
                break
            if system.truncated:
                break
    finally:
        system.close()

    if not blocked:
        raise RuntimeError(
            f"Scenario {scenario['name']} ended before the corridor was blocked"
        )

    if arrived:
        recovery_steps = grid_steps - block_step
        manual_map_update_needed = 0
    else:
        recovery_steps = ""
        if method == EXTERNAL_EVAL_MODULE_METHOD:
            manual_map_update_needed = 1
        elif original is not None:
            manual_map_update_needed = original.manual_map_update_needed or 1

    return {
        "method": method,
        "scenario": scenario["name"],
        "seed": seed,
        "episode": episode,
        "block_xy": scenario["block_xy"],
        "block_after_pose": scenario["block_after_pose"],
        "arrival": int(arrived),
        "grid_steps": grid_steps,
        "recovery_steps": recovery_steps,
        "collisions_after_event": collisions_after_event,
        "manual_map_update_needed": int(manual_map_update_needed),
        "block_step": block_step,
    }


def summarize_eval(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["seed"])].append(row)
    summary = []
    for method, seed in sorted(grouped):
        items = grouped[(method, seed)]
        summary.append(
            {
                "method": method,
                "seed": seed,
                "episodes": len(items),
                "arrival_rate": float(np.mean([item["arrival"] for item in items])),
                "avg_recovery_steps": _mean([item["recovery_steps"] for item in items]),
                "avg_collisions_after_event": float(
                    np.mean([item["collisions_after_event"] for item in items])
                ),
                "manual_map_update_rate": float(
                    np.mean([item["manual_map_update_needed"] for item in items])
                ),
            }
        )
    return summary


def run_external_eval_protocol():
    require_external_eval_protocol_frozen()
    require_external_nav_interface_frozen()

    print("External engineering evaluation")
    print(
        f"  sim=minigrid, map=11x11, start={EXTERNAL_EVAL_START}, "
        f"goal={EXTERNAL_EVAL_GOAL}"
    )
    print(
        f"  methods={list(EXTERNAL_EVAL_METHODS)}, "
        f"scenarios={[item['name'] for item in EXTERNAL_EVAL_SCENARIOS]}"
    )
    print(
        f"  max_grid_steps={EXTERNAL_EVAL_MAX_GRID_STEPS}, "
        f"episodes={EXTERNAL_EVAL_EPISODES}, seeds={list(EXTERNAL_EVAL_SEEDS)}"
    )

    episode_fields = [
        "method",
        "scenario",
        "seed",
        "episode",
        "block_xy",
        "block_after_pose",
        "arrival",
        "grid_steps",
        "recovery_steps",
        "collisions_after_event",
        "manual_map_update_needed",
        "block_step",
    ]
    summary_fields = [
        "method",
        "seed",
        "episodes",
        "arrival_rate",
        "avg_recovery_steps",
        "avg_collisions_after_event",
        "manual_map_update_rate",
    ]

    rows = []
    for seed in EXTERNAL_EVAL_SEEDS:
        for scenario in EXTERNAL_EVAL_SCENARIOS:
            for method in EXTERNAL_EVAL_METHODS:
                for episode in range(EXTERNAL_EVAL_EPISODES):
                    print(
                        f"Running method={method}, scenario={scenario['name']}, "
                        f"seed={seed}, episode={episode}"
                    )
                    rows.append(run_eval_episode(method, scenario, seed, episode))

    summary_rows = summarize_eval(rows)
    episode_path = os.path.join(EXTERNAL_EVAL_RESULTS_DIR, EXTERNAL_EVAL_EPISODE_LOG)
    summary_path = os.path.join(EXTERNAL_EVAL_RESULTS_DIR, EXTERNAL_EVAL_SUMMARY_LOG)
    write_csv(episode_path, rows, episode_fields)
    write_csv(summary_path, summary_rows, summary_fields)
    print(f"Wrote {episode_path}")
    print(f"Wrote {summary_path}")

    print("Across-seed mean ± std")
    for method in EXTERNAL_EVAL_METHODS:
        method_rows = [row for row in summary_rows if row["method"] == method]
        arrival = [row["arrival_rate"] for row in method_rows]
        recovery = [
            row["avg_recovery_steps"]
            for row in method_rows
            if row["avg_recovery_steps"] != ""
        ]
        collisions = [row["avg_collisions_after_event"] for row in method_rows]
        manual = [row["manual_map_update_rate"] for row in method_rows]
        recovery_text = (
            f"{float(np.mean(recovery)):.1f}±{float(np.std(recovery)):.1f}"
            if recovery
            else ""
        )
        print(
            f"{method}: "
            f"arrival={float(np.mean(arrival)):.3f}±{float(np.std(arrival)):.3f}, "
            f"recovery_steps={recovery_text}, "
            f"collisions_after_event={float(np.mean(collisions)):.1f}±{float(np.std(collisions)):.1f}, "
            f"manual_map_update={float(np.mean(manual)):.3f}±{float(np.std(manual)):.3f}"
        )
    return rows, summary_rows


if __name__ == "__main__":
    run_external_eval_protocol()
