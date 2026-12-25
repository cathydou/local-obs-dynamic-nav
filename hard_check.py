"""Headless harder-scenario runner.

Copied from the generality-check runner, then pointed at the frozen
hard-check protocol. This check is separate from Level 5 and from
the frozen generality check. It compares local occupancy updates
with global clear under local observation on the three harder tasks.
"""

import os
from collections import defaultdict

import numpy as np

from benchmark_config import (
    HARD_BLOCK_MAX_DISTANCE,
    HARD_BLOCK_RULE,
    HARD_BLOCKS_PER_EVENT,
    HARD_CHANGE_COUNT_MAX,
    HARD_CHANGE_COUNT_MIN,
    HARD_EPISODE_LOG_NAMES,
    HARD_GLOBAL_CLEAR_METHOD,
    HARD_GOAL,
    HARD_GOAL_CHANGE_MIN_DISTANCE,
    HARD_HEIGHT,
    HARD_INDEPENDENT_ENV_PER_METHOD,
    HARD_LAYOUT_CLOSE_ATTEMPTS,
    HARD_LAYOUT_RULE,
    HARD_LOCAL_METHOD,
    HARD_MAX_STEPS,
    HARD_METHODS,
    HARD_NUM_EPISODES,
    HARD_RESULTS_DIR,
    HARD_SEEDS,
    HARD_START,
    HARD_SUMMARY_LOG_NAMES,
    HARD_TASKS,
    HARD_TEMPORARY_BLOCK_DURATION,
    HARD_UPDATE_GOAL_ON_RESET,
    HARD_VISUALIZATION,
    HARD_WIDTH,
    episode_seed,
    hard_change_count,
    hard_event_steps,
    require_hard_protocol_frozen,
)
from global_clear_occupancy_navigator import GlobalClearOccupancyNavigator
from hard_check_env import HardCheckEnv
from local_occupancy_navigator import LocalOccupancyNavigator
from navigator_interface import normalize_observation
from occupancy_map import BLOCKED, FREE
from occupancy_map import ACTION_DELTA


def hard_blocks_per_event(task):
    require_hard_protocol_frozen()
    if task == "multi_block":
        return HARD_BLOCKS_PER_EVENT
    if task in ("overlapping_temporary", "block_and_goal_change"):
        return 1
    raise ValueError(f"Unknown hard-check task: {task}")


def make_hard_env(task, seed, change_count):
    require_hard_protocol_frozen()
    if task not in HARD_TASKS:
        raise ValueError(f"Unknown hard-check task: {task}")
    return HardCheckEnv(
        height=HARD_HEIGHT,
        width=HARD_WIDTH,
        seed=seed,
        task=task,
        start=HARD_START,
        goal=HARD_GOAL,
        event_steps=hard_event_steps(change_count),
        temporary_block_duration=HARD_TEMPORARY_BLOCK_DURATION,
        block_rule=HARD_BLOCK_RULE,
        block_max_distance=HARD_BLOCK_MAX_DISTANCE,
        blocks_per_event=hard_blocks_per_event(task),
        goal_change_min_distance=HARD_GOAL_CHANGE_MIN_DISTANCE,
        layout_rule=HARD_LAYOUT_RULE,
        layout_close_attempts=HARD_LAYOUT_CLOSE_ATTEMPTS,
        max_steps=HARD_MAX_STEPS,
    )


def make_hard_navigator(method):
    require_hard_protocol_frozen()
    if method == HARD_LOCAL_METHOD:
        return LocalOccupancyNavigator(HARD_HEIGHT, HARD_WIDTH)
    if method == HARD_GLOBAL_CLEAR_METHOD:
        return GlobalClearOccupancyNavigator(HARD_HEIGHT, HARD_WIDTH)
    raise ValueError(f"Unknown hard-check method: {method}")


def _true_edge_status(env, cell, action):
    delta_row, delta_col = ACTION_DELTA[int(action)]
    target = (int(cell[0]) + delta_row, int(cell[1]) + delta_col)
    if not (0 <= target[0] < env.height and 0 <= target[1] < env.width):
        return BLOCKED
    if env.maze[target] == 1:
        return BLOCKED
    return FREE


def _memory_scores(navigator, env):
    stale = 0
    retained_correct = 0
    for cell, action, status in navigator.occupancy_map.known_edges():
        if status not in (FREE, BLOCKED):
            continue
        if status == _true_edge_status(env, cell, action):
            retained_correct += 1
        else:
            stale += 1
    return stale, retained_correct


def run_hard_episode(method, task, run_seed, episode):
    seed = episode_seed(run_seed, episode)
    change_count = hard_change_count(seed)
    env = make_hard_env(task, seed, change_count)
    navigator = make_hard_navigator(method)
    observation, _ = env.reset(seed=seed)
    navigator.reset_memory()
    if HARD_UPDATE_GOAL_ON_RESET:
        navigator.set_goal(tuple(int(x) for x in env.goal_pos))

    last_action = None
    first_event_step = None
    collisions_after_event = 0
    stale_memory_steps = 0
    retained_correct_total = 0
    scored_steps = 0
    success = False
    stop_reason = "timeout"

    for _ in range(HARD_MAX_STEPS):
        current_goal = tuple(int(x) for x in env.goal_pos)
        if navigator.goal_pos != current_goal:
            navigator.set_goal(current_goal)
        normalized = normalize_observation(observation, env.height, env.width)
        navigator.update(normalized, last_action)
        stale, retained = _memory_scores(navigator, env)
        stale_memory_steps += stale
        retained_correct_total += retained
        scored_steps += 1

        position = tuple(int(x) for x in env.current_pos)
        if position == current_goal:
            success = True
            stop_reason = "arrived"
            break

        action = navigator.next_action()
        if action is None:
            stop_reason = "no_path"
            break

        previous = position
        observation, _, done, _, info = env.step(action)
        last_action = action
        moved = tuple(int(x) for x in env.current_pos) != previous
        if first_event_step is None and env.change_steps:
            first_event_step = env.change_steps[0]
        if first_event_step is not None and env._steps >= first_event_step and not moved:
            collisions_after_event += 1
        if info.get("goal_changed"):
            navigator.set_goal(tuple(int(x) for x in env.goal_pos))
        if done:
            success = tuple(int(x) for x in env.current_pos) == tuple(
                int(x) for x in env.goal_pos
            )
            stop_reason = "arrived" if success else "timeout"
            break

    recovery_steps = ""
    if success and first_event_step is not None:
        recovery_steps = env._steps - first_event_step
    elif success:
        recovery_steps = env._steps

    retained_correct_edges = (
        retained_correct_total / scored_steps if scored_steps else 0.0
    )
    return {
        "method": method,
        "task": task,
        "seed": run_seed,
        "episode": episode,
        "episode_seed": seed,
        "change_count": change_count,
        "success": int(success),
        "steps": env._steps,
        "recovery_steps": recovery_steps,
        "collisions_after_event": collisions_after_event,
        "stale_memory_steps": stale_memory_steps,
        "retained_correct_edges": retained_correct_edges,
        "first_event_step": first_event_step if first_event_step is not None else "",
        "layout_rule": HARD_LAYOUT_RULE,
        "stop_reason": stop_reason,
    }


def run_hard_method(method, task, seed, num_episodes):
    rows = []
    for episode in range(num_episodes):
        rows.append(run_hard_episode(method, task, seed, episode))
    return rows


def _mean(values):
    values = [value for value in values if value != ""]
    if not values:
        return ""
    return float(np.mean(values))


def summarize_hard(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["task"], row["seed"])].append(row)
    summary = []
    for method, task, seed in sorted(grouped):
        items = grouped[(method, task, seed)]
        summary.append(
            {
                "method": method,
                "task": task,
                "seed": seed,
                "episodes": len(items),
                "success_rate": float(np.mean([item["success"] for item in items])),
                "avg_recovery_steps": _mean([item["recovery_steps"] for item in items]),
                "avg_collisions_after_event": float(
                    np.mean([item["collisions_after_event"] for item in items])
                ),
                "avg_stale_memory_steps": float(
                    np.mean([item["stale_memory_steps"] for item in items])
                ),
                "avg_retained_correct_edges": float(
                    np.mean([item["retained_correct_edges"] for item in items])
                ),
                "avg_change_count": float(
                    np.mean([item["change_count"] for item in items])
                ),
                "arrived_rate": float(
                    np.mean([item["stop_reason"] == "arrived" for item in items])
                ),
                "no_path_rate": float(
                    np.mean([item["stop_reason"] == "no_path" for item in items])
                ),
                "timeout_rate": float(
                    np.mean([item["stop_reason"] == "timeout" for item in items])
                ),
            }
        )
    return summary


def write_csv(path, rows, fieldnames):
    import csv

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def rows_equal(left, right):
    if len(left) != len(right):
        return False
    keys = list(left[0].keys()) if left else []
    for first, second in zip(left, right):
        for key in keys:
            if first[key] != second[key]:
                return False
    return True


def run_hard_protocol(methods, seeds, num_episodes, check_reproducibility):
    require_hard_protocol_frozen()
    if HARD_VISUALIZATION:
        raise RuntimeError("Hard check must run without visualization")
    if not HARD_INDEPENDENT_ENV_PER_METHOD:
        raise RuntimeError("Hard check must use one environment per method")

    print("Harder-scenario protocol")
    print(f"  map={HARD_HEIGHT}x{HARD_WIDTH}, layout={HARD_LAYOUT_RULE}")
    print(f"  tasks={list(HARD_TASKS)}, methods={list(methods)}")
    print(
        f"  changes={HARD_CHANGE_COUNT_MIN}-{HARD_CHANGE_COUNT_MAX}, "
        f"max_steps={HARD_MAX_STEPS}, episodes={num_episodes}, seeds={list(seeds)}"
    )

    episode_fields = [
        "method",
        "task",
        "seed",
        "episode",
        "episode_seed",
        "change_count",
        "success",
        "steps",
        "recovery_steps",
        "collisions_after_event",
        "stale_memory_steps",
        "retained_correct_edges",
        "first_event_step",
        "layout_rule",
        "stop_reason",
    ]
    summary_fields = [
        "method",
        "task",
        "seed",
        "episodes",
        "success_rate",
        "avg_recovery_steps",
        "avg_collisions_after_event",
        "avg_stale_memory_steps",
        "avg_retained_correct_edges",
        "avg_change_count",
        "arrived_rate",
        "no_path_rate",
        "timeout_rate",
    ]

    for task in HARD_TASKS:
        all_rows = []
        for seed in seeds:
            for method in methods:
                print(f"Running task={task}, method={method}, seed={seed}")
                rows = run_hard_method(method, task, seed, num_episodes)
                if check_reproducibility:
                    repeat_rows = run_hard_method(method, task, seed, num_episodes)
                    if not rows_equal(rows, repeat_rows):
                        raise RuntimeError(
                            f"Reproducibility check failed for task={task}, "
                            f"method={method}, seed={seed}"
                        )
                    print(
                        f"  reproducibility check passed for task={task}, "
                        f"method={method}, seed={seed}"
                    )
                all_rows.extend(rows)

        episode_path = os.path.join(HARD_RESULTS_DIR, HARD_EPISODE_LOG_NAMES[task])
        summary_path = os.path.join(HARD_RESULTS_DIR, HARD_SUMMARY_LOG_NAMES[task])
        summary_rows = summarize_hard(all_rows)
        write_csv(episode_path, all_rows, episode_fields)
        write_csv(summary_path, summary_rows, summary_fields)
        print(f"Wrote {episode_path}")
        print(f"Wrote {summary_path}")
        for method in methods:
            method_rows = [row for row in summary_rows if row["method"] == method]
            print(
                f"{task} {method}: "
                f"success={float(np.mean([row['success_rate'] for row in method_rows]))}, "
                f"recovery_steps={_mean([row['avg_recovery_steps'] for row in method_rows])}, "
                f"collisions_after_event={float(np.mean([row['avg_collisions_after_event'] for row in method_rows]))}, "
                f"stale_memory_steps={float(np.mean([row['avg_stale_memory_steps'] for row in method_rows]))}, "
                f"retained_correct_edges={float(np.mean([row['avg_retained_correct_edges'] for row in method_rows]))}, "
                f"arrived_rate={float(np.mean([row['arrived_rate'] for row in method_rows]))}, "
                f"no_path_rate={float(np.mean([row['no_path_rate'] for row in method_rows]))}, "
                f"timeout_rate={float(np.mean([row['timeout_rate'] for row in method_rows]))}"
            )


def main():
    run_hard_protocol(
        methods=list(HARD_METHODS),
        seeds=list(HARD_SEEDS),
        num_episodes=HARD_NUM_EPISODES,
        check_reproducibility=False,
    )


if __name__ == "__main__":
    main()
