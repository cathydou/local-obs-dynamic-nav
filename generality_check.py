"""Headless generality-check runner.

This check is separate from the frozen Level-5 official protocol.
It compares local occupancy updates with global clear under local
observation on larger, more variable maps.
"""

import os
from collections import defaultdict

import numpy as np

from benchmark_config import (
    CHECK_BLOCK_MAX_DISTANCE,
    CHECK_BLOCK_RULE,
    CHECK_CHANGE_COUNT_MAX,
    CHECK_CHANGE_COUNT_MIN,
    CHECK_EPISODE_LOG_NAMES,
    CHECK_GLOBAL_CLEAR_METHOD,
    CHECK_GOAL,
    CHECK_GOAL_CHANGE_MIN_DISTANCE,
    CHECK_HEIGHT,
    CHECK_INDEPENDENT_ENV_PER_METHOD,
    CHECK_LAYOUT_CLOSE_ATTEMPTS,
    CHECK_LAYOUT_RULE,
    CHECK_LOCAL_METHOD,
    CHECK_MAX_STEPS,
    CHECK_METHODS,
    CHECK_NUM_EPISODES,
    CHECK_RESULTS_DIR,
    CHECK_SEEDS,
    CHECK_START,
    CHECK_SUMMARY_LOG_NAMES,
    CHECK_TASKS,
    CHECK_TEMPORARY_BLOCK_DURATION,
    CHECK_UPDATE_GOAL_ON_RESET,
    CHECK_VISUALIZATION,
    CHECK_WIDTH,
    episode_seed,
    require_check_protocol_frozen,
    check_change_count,
    check_event_steps,
)
from generality_check_env import GeneralityCheckEnv
from global_clear_occupancy_navigator import GlobalClearOccupancyNavigator
from local_occupancy_navigator import LocalOccupancyNavigator
from navigator_interface import normalize_observation
from occupancy_map import BLOCKED, FREE
from occupancy_map import ACTION_DELTA


def make_check_env(task, seed, change_count):
    require_check_protocol_frozen()
    return GeneralityCheckEnv(
        height=CHECK_HEIGHT,
        width=CHECK_WIDTH,
        seed=seed,
        task=task,
        start=CHECK_START,
        goal=CHECK_GOAL,
        event_steps=check_event_steps(change_count),
        temporary_block_duration=CHECK_TEMPORARY_BLOCK_DURATION,
        block_rule=CHECK_BLOCK_RULE,
        block_max_distance=CHECK_BLOCK_MAX_DISTANCE,
        goal_change_min_distance=CHECK_GOAL_CHANGE_MIN_DISTANCE,
        layout_rule=CHECK_LAYOUT_RULE,
        layout_close_attempts=CHECK_LAYOUT_CLOSE_ATTEMPTS,
        max_steps=CHECK_MAX_STEPS,
    )


def make_check_navigator(method):
    require_check_protocol_frozen()
    if method == CHECK_LOCAL_METHOD:
        return LocalOccupancyNavigator(CHECK_HEIGHT, CHECK_WIDTH)
    if method == CHECK_GLOBAL_CLEAR_METHOD:
        return GlobalClearOccupancyNavigator(CHECK_HEIGHT, CHECK_WIDTH)
    raise ValueError(f"Unknown generality-check method: {method}")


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


def run_check_episode(method, task, run_seed, episode):
    seed = episode_seed(run_seed, episode)
    change_count = check_change_count(seed)
    env = make_check_env(task, seed, change_count)
    navigator = make_check_navigator(method)
    observation, _ = env.reset(seed=seed)
    navigator.reset_memory()
    if CHECK_UPDATE_GOAL_ON_RESET:
        navigator.set_goal(tuple(int(x) for x in env.goal_pos))

    last_action = None
    first_event_step = None
    collisions_after_event = 0
    stale_memory_steps = 0
    retained_correct_total = 0
    scored_steps = 0
    success = False

    for _ in range(CHECK_MAX_STEPS):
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
            break

        action = navigator.next_action()
        if action is None:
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
        "layout_rule": CHECK_LAYOUT_RULE,
    }


def run_check_method(method, task, seed, num_episodes):
    rows = []
    for episode in range(num_episodes):
        rows.append(run_check_episode(method, task, seed, episode))
    return rows


def _mean(values):
    values = [value for value in values if value != ""]
    if not values:
        return ""
    return float(np.mean(values))


def summarize_check(rows):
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


def run_generality_protocol(methods, seeds, num_episodes, check_reproducibility):
    require_check_protocol_frozen()
    if CHECK_VISUALIZATION:
        raise RuntimeError("Generality check must run without visualization")
    if not CHECK_INDEPENDENT_ENV_PER_METHOD:
        raise RuntimeError("Generality check must use one environment per method")

    print("Generality-check protocol")
    print(f"  map={CHECK_HEIGHT}x{CHECK_WIDTH}, layout={CHECK_LAYOUT_RULE}")
    print(f"  tasks={list(CHECK_TASKS)}, methods={list(methods)}")
    print(
        f"  changes={CHECK_CHANGE_COUNT_MIN}-{CHECK_CHANGE_COUNT_MAX}, "
        f"max_steps={CHECK_MAX_STEPS}, episodes={num_episodes}, seeds={list(seeds)}"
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
    ]

    for task in CHECK_TASKS:
        all_rows = []
        for seed in seeds:
            for method in methods:
                print(f"Running task={task}, method={method}, seed={seed}")
                rows = run_check_method(method, task, seed, num_episodes)
                if check_reproducibility:
                    repeat_rows = run_check_method(method, task, seed, num_episodes)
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

        episode_path = os.path.join(CHECK_RESULTS_DIR, CHECK_EPISODE_LOG_NAMES[task])
        summary_path = os.path.join(CHECK_RESULTS_DIR, CHECK_SUMMARY_LOG_NAMES[task])
        summary_rows = summarize_check(all_rows)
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
                f"retained_correct_edges={float(np.mean([row['avg_retained_correct_edges'] for row in method_rows]))}"
            )


def main():
    run_generality_protocol(
        methods=list(CHECK_METHODS),
        seeds=list(CHECK_SEEDS),
        num_episodes=CHECK_NUM_EPISODES,
        check_reproducibility=False,
    )


if __name__ == "__main__":
    main()
