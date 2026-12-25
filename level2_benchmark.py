"""Official Level-2 metric collection for the three change tasks."""

import os
from collections import defaultdict

import numpy as np

from benchmark_config import (
    LEVEL2_ADAPTATION_THRESHOLD,
    LEVEL2_EPISODE_LOG_NAMES,
    LEVEL2_EVENT_LOG_NAMES,
    LEVEL2_EVENT_STEP,
    LEVEL2_FALSE_PERMANENT_HORIZON,
    LEVEL2_INDEPENDENT_ENV_PER_METHOD,
    LEVEL2_MAX_STEPS,
    LEVEL2_METHODS,
    LEVEL2_RESULTS_DIR,
    LEVEL2_RETURN_TO_OLD_PATH_HORIZON,
    LEVEL2_SHELF_AISLE_MAP,
    LEVEL2_SUMMARY_LOG_NAMES,
    LEVEL2_TASK_METRICS,
    LEVEL2_TASKS,
    LEVEL2_UPDATE_GOAL_ON_RESET,
    LEVEL2_VISUALIZATION,
    episode_seed,
)
from occupancy_map import BLOCKED, FREE
from run_benchmark import (
    make_agent,
    seed_everything,
    write_csv,
    _agent_detection_marker,
    _agent_has_occupancy,
    _count_stale_edges,
    _incoming_edges,
    _mean_optional,
    _std_optional,
)
from shelf_aisle_env import LEVEL2_REOPEN_STEP, ShelfAisleEnv

ACTION_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def make_level2_env(seed, task):
    env = ShelfAisleEnv(seed=seed, task=task)
    env.max_steps = LEVEL2_MAX_STEPS
    env.action_space.seed(seed)
    return env


def make_level2_agent(method, env, seed):
    if method not in LEVEL2_METHODS:
        raise ValueError(f"Unknown Level-2 method: {method}")
    agent = make_agent(method, env, seed)
    if hasattr(agent, "adaptation_threshold"):
        agent.adaptation_threshold = LEVEL2_ADAPTATION_THRESHOLD
    return agent


def prepare_level2_episode(env, agent, seed):
    state, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    if hasattr(agent, "begin_episode"):
        agent.begin_episode()
    if LEVEL2_UPDATE_GOAL_ON_RESET and hasattr(agent, "set_goal_position"):
        agent.set_goal_position(env.goal_pos)
    return np.array(state, copy=True)


def _supports_detection(method):
    return method != "qlearning"


def _occupancy_snapshot(agent):
    if not _agent_has_occupancy(agent):
        return None
    return {
        (tuple(cell), int(action)): status
        for cell, action, status in agent.known_occupancy_edges()
    }


def _target_cell(env, state, action):
    delta = env.ACTIONS[int(action)]
    target = np.array(state) + delta
    if (target < 0).any() or (target >= env.size).any():
        return None
    return tuple(int(x) for x in target)


def _cell_has_status(agent, env, cell, status):
    if cell is None or not _agent_has_occupancy(agent):
        return False
    for neighbor, action in _incoming_edges(env, cell):
        if agent.query_occupancy(neighbor, action) == status:
            return True
    return False


def _shelf_edges_snapshot(snapshot):
    if snapshot is None:
        return None
    shelf_edges = {}
    size = len(LEVEL2_SHELF_AISLE_MAP)
    for (cell, action), status in snapshot.items():
        delta_row, delta_col = ACTION_DELTAS[action]
        target = (cell[0] + delta_row, cell[1] + delta_col)
        if (
            0 <= target[0] < size
            and 0 <= target[1] < size
            and LEVEL2_SHELF_AISLE_MAP[target[0]][target[1]] == 1
        ):
            shelf_edges[(cell, action)] = status
    return shelf_edges


def _map_retention(before, after):
    if before is None or after is None:
        return "", ""
    retained = 1
    cleared = 0
    for edge, status in before.items():
        if edge not in after:
            return 0, 1
        if after[edge] != status:
            retained = 0
    return retained, cleared


def run_level2_episode(env, agent, method):
    state = np.array(env.current_pos, copy=True)
    steps = 0
    collisions_after_event = 0
    done = False
    supports_detection = _supports_detection(method)
    has_occupancy = _agent_has_occupancy(agent)

    confirm_block_step = None
    returned_to_old_path = 0
    treated_permanent_as_temporary = 0
    occupancy_before_event = None
    occupancy_after_event = None
    saw_detection = False

    reopen_seen = False
    confirm_reopen_step = None
    rediscovered_step = None
    traversed_after_reopen = False
    stale_memory_steps = 0
    horizon_checked = False
    treated_temporary_as_permanent = ""

    while not done and steps < LEVEL2_MAX_STEPS:
        if env._steps + 1 == LEVEL2_EVENT_STEP:
            occupancy_before_event = _shelf_edges_snapshot(_occupancy_snapshot(agent))

        action = int(agent.select_action(state))
        next_state, reward, done, _, info = env.step(action)
        collided = bool(reward <= env.COLLISION_PENALTY)
        target = _target_cell(env, state, action)
        attempted_blocked_cell = (
            env.blocked_cell is not None and target == env.blocked_cell
        )

        if env._steps > LEVEL2_EVENT_STEP and collided:
            collisions_after_event += 1

        previous_detection = _agent_detection_marker(agent)
        agent.learn(state, action, reward, next_state, done, steps)
        current_detection = _agent_detection_marker(agent)
        if (
            supports_detection
            and getattr(agent, "env_change_detected", False)
            and current_detection != previous_detection
        ):
            saw_detection = True

        if info.get("goal_changed") and hasattr(agent, "set_goal_position"):
            agent.set_goal_position(env.goal_pos)
            occupancy_after_event = _shelf_edges_snapshot(_occupancy_snapshot(agent))

        if env.blocked_cell is not None:
            if confirm_block_step is None and (
                (attempted_blocked_cell and collided)
                or _cell_has_status(agent, env, env.blocked_cell, BLOCKED)
            ):
                confirm_block_step = env._steps

            if (
                env.task == "permanent_block"
                and confirm_block_step is not None
                and confirm_block_step < env._steps <= (
                    confirm_block_step + LEVEL2_RETURN_TO_OLD_PATH_HORIZON
                )
                and attempted_blocked_cell
            ):
                returned_to_old_path = 1

            if (
                env.task == "permanent_block"
                and env.maze[env.blocked_cell] == 1
                and _cell_has_status(agent, env, env.blocked_cell, FREE)
            ):
                treated_permanent_as_temporary = 1

        if env.task == "temporary_block" and env.reopened:
            reopen_seen = True
            if (
                confirm_reopen_step is None
                and _cell_has_status(agent, env, env.blocked_cell, FREE)
            ):
                confirm_reopen_step = env._steps
            moved = tuple(int(x) for x in next_state) != tuple(int(x) for x in state)
            if moved and tuple(int(x) for x in next_state) == env.blocked_cell:
                traversed_after_reopen = True
                if rediscovered_step is None:
                    rediscovered_step = env._steps
                if confirm_reopen_step is None:
                    confirm_reopen_step = env._steps
            if has_occupancy:
                stale_memory_steps += _count_stale_edges(env, agent)
            if (
                not horizon_checked
                and env._steps >= LEVEL2_REOPEN_STEP + LEVEL2_FALSE_PERMANENT_HORIZON
            ):
                still_blocked_memory = _cell_has_status(
                    agent, env, env.blocked_cell, BLOCKED
                )
                treated_temporary_as_permanent = int(
                    (not traversed_after_reopen) or still_blocked_memory
                )
                horizon_checked = True

        state = np.array(next_state, copy=True)
        steps += 1

    success = bool(np.array_equal(state, env.goal_pos))
    recovery_steps = (steps - LEVEL2_EVENT_STEP) if success else ""

    detect_delay = ""
    detect_delay_appear = ""
    detect_delay_reopen = ""
    if env.task == "goal_change":
        detect_delay = 0 if hasattr(agent, "set_goal_position") else ""
    elif supports_detection and confirm_block_step is not None:
        delay = confirm_block_step - LEVEL2_EVENT_STEP
        if env.task == "permanent_block":
            detect_delay = delay
        else:
            detect_delay_appear = delay

    if (
        env.task == "temporary_block"
        and supports_detection
        and confirm_reopen_step is not None
    ):
        detect_delay_reopen = confirm_reopen_step - LEVEL2_REOPEN_STEP

    reopen_rediscovery_steps = ""
    if env.task == "temporary_block" and reopen_seen:
        if rediscovered_step is not None:
            reopen_rediscovery_steps = rediscovered_step - LEVEL2_REOPEN_STEP
        else:
            reopen_rediscovery_steps = steps - LEVEL2_REOPEN_STEP
        if not horizon_checked:
            still_blocked_memory = _cell_has_status(
                agent, env, env.blocked_cell, BLOCKED
            )
            treated_temporary_as_permanent = int(
                (not traversed_after_reopen) or still_blocked_memory
            )

    map_retained = ""
    treated_goal_change_as_map_failure = ""
    if env.task == "goal_change":
        map_retained, treated_goal_change_as_map_failure = _map_retention(
            occupancy_before_event, occupancy_after_event
        )

    if env.task == "permanent_block" and confirm_block_step is None:
        returned_to_old_path = ""

    if not has_occupancy:
        treated_permanent_as_temporary = (
            "" if env.task == "permanent_block" else treated_permanent_as_temporary
        )
        if env.task == "temporary_block" and treated_temporary_as_permanent != "":
            treated_temporary_as_permanent = int(not traversed_after_reopen)
        stale_memory_steps = ""
        map_retained = ""
        treated_goal_change_as_map_failure = ""

    result = {
        "success": int(success),
        "steps": steps,
        "recovery_steps": recovery_steps,
        "collisions_after_event": collisions_after_event,
        "event_step": LEVEL2_EVENT_STEP,
        "goal_pos": tuple(int(x) for x in env.goal_pos),
        "blocked_cell": env.blocked_cell if env.blocked_cell is not None else "",
        "detected_change": int(saw_detection) if supports_detection else "",
    }

    if env.task == "permanent_block":
        result.update({
            "detect_delay": detect_delay if supports_detection else "",
            "returned_to_old_path": returned_to_old_path,
            "treated_permanent_as_temporary": treated_permanent_as_temporary,
        })
    elif env.task == "temporary_block":
        result.update({
            "detect_delay_appear": detect_delay_appear if supports_detection else "",
            "detect_delay_reopen": detect_delay_reopen if supports_detection else "",
            "reopen_rediscovery_steps": reopen_rediscovery_steps,
            "treated_temporary_as_permanent": treated_temporary_as_permanent,
            "stale_memory_steps": (
                stale_memory_steps if has_occupancy and reopen_seen else ""
            ),
            "reopen_step": env.reopen_step if env.reopen_step is not None else "",
        })
    else:
        result.update({
            "detect_delay": detect_delay,
            "map_retained": map_retained,
            "treated_goal_change_as_map_failure": treated_goal_change_as_map_failure,
            "previous_goal": env.previous_goal if env.previous_goal is not None else "",
        })
    return result


def run_level2_method(method, task, run_seed, num_episodes):
    if not LEVEL2_INDEPENDENT_ENV_PER_METHOD:
        raise RuntimeError("Level-2 protocol requires an independent environment per method")
    seed_everything(run_seed)
    env = make_level2_env(run_seed, task)
    agent = make_level2_agent(method, env, run_seed)
    rows = []
    event_rows = []

    for episode in range(num_episodes):
        current_episode_seed = episode_seed(run_seed, episode)
        prepare_level2_episode(env, agent, current_episode_seed)
        result = run_level2_episode(env, agent, method)
        rows.append({
            "method": method,
            "task": task,
            "seed": run_seed,
            "episode": episode,
            "episode_seed": current_episode_seed,
            **result,
        })
        event_rows.append({
            "method": method,
            "task": task,
            "seed": run_seed,
            "episode": episode,
            "episode_seed": current_episode_seed,
            "event_index": 0,
            "event_step": LEVEL2_EVENT_STEP,
            "event_type": task,
            "success": result["success"],
            "recovery_steps": result["recovery_steps"],
            "collisions_after_event": result["collisions_after_event"],
        })
        if task == "temporary_block" and result.get("reopen_step") != "":
            event_rows.append({
                "method": method,
                "task": task,
                "seed": run_seed,
                "episode": episode,
                "episode_seed": current_episode_seed,
                "event_index": 1,
                "event_step": result["reopen_step"],
                "event_type": "temporary_reopen",
                "success": result["success"],
                "recovery_steps": result["recovery_steps"],
                "collisions_after_event": result["collisions_after_event"],
            })

    env.close()
    return rows, event_rows


def _summary_metrics(task):
    metrics = ["recovery_steps", "collisions_after_event"]
    for metric in LEVEL2_TASK_METRICS[task]:
        if metric not in metrics:
            metrics.append(metric)
    return metrics


def summarize_level2(rows, task):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["seed"])].append(row)

    summary = []
    for (method, seed), items in grouped.items():
        row = {
            "method": method,
            "task": task,
            "seed": seed,
            "episodes": len(items),
            "success_rate": float(np.mean([item["success"] for item in items])),
        }
        for metric in _summary_metrics(task):
            row[f"avg_{metric}"] = _mean_optional([item[metric] for item in items])
        summary.append(row)
    return summary


def summarize_level2_across_seeds(summary_rows, task):
    grouped = defaultdict(list)
    for row in summary_rows:
        grouped[row["method"]].append(row)

    metric_keys = ["success_rate"] + [f"avg_{metric}" for metric in _summary_metrics(task)]
    overall = []
    for method, items in grouped.items():
        row = {"method": method, "task": task, "seeds": len(items)}
        for metric in metric_keys:
            values = [item[metric] for item in items]
            row[f"{metric}_mean"] = _mean_optional(values)
            row[f"{metric}_std"] = _std_optional(values)
        overall.append(row)
    return overall


def episode_fields_for_task(task):
    fields = [
        "method", "task", "seed", "episode", "episode_seed",
        "success", "steps", "recovery_steps", "collisions_after_event",
        "event_step", "goal_pos", "blocked_cell", "detected_change",
    ]
    fields.extend(LEVEL2_TASK_METRICS[task])
    extras = {
        "temporary_block": ["reopen_step"],
        "goal_change": ["previous_goal"],
    }
    fields.extend(extras.get(task, []))
    unique = []
    for field in fields:
        if field not in unique:
            unique.append(field)
    return unique


def event_fields():
    return [
        "method", "task", "seed", "episode", "episode_seed",
        "event_index", "event_step", "event_type",
        "success", "recovery_steps", "collisions_after_event",
    ]


def summary_fields_for_task(task):
    fields = ["method", "task", "seed", "episodes", "success_rate"]
    for metric in _summary_metrics(task):
        fields.append(f"avg_{metric}")
    return fields


def rows_equal_level2(left, right):
    if len(left) != len(right):
        return False
    keys = list(left[0].keys()) if left else []
    for first, second in zip(left, right):
        for key in keys:
            if first[key] != second[key]:
                return False
    return True


def run_level2_protocol(methods, seeds, num_episodes, check_reproducibility):
    if LEVEL2_VISUALIZATION:
        raise RuntimeError("Official Level-2 benchmark must run without visualization")

    print("Official Level-2 protocol")
    print(f"  tasks={list(LEVEL2_TASKS)}, methods={list(methods)}")
    print(f"  event_step={LEVEL2_EVENT_STEP}, reopen_step={LEVEL2_REOPEN_STEP}")
    print(f"  max_steps={LEVEL2_MAX_STEPS}, episodes={num_episodes}, seeds={list(seeds)}")

    for task in LEVEL2_TASKS:
        all_rows = []
        all_event_rows = []
        for seed in seeds:
            for method in methods:
                print(f"Running task={task}, method={method}, seed={seed}")
                rows, event_rows = run_level2_method(method, task, seed, num_episodes)
                if check_reproducibility:
                    repeat_rows, repeat_event_rows = run_level2_method(
                        method, task, seed, num_episodes
                    )
                    if (
                        not rows_equal_level2(rows, repeat_rows)
                        or not rows_equal_level2(event_rows, repeat_event_rows)
                    ):
                        raise RuntimeError(
                            f"Reproducibility check failed for task={task}, "
                            f"method={method}, seed={seed}"
                        )
                    print(
                        f"  reproducibility check passed for task={task}, "
                        f"method={method}, seed={seed}"
                    )
                all_rows.extend(rows)
                all_event_rows.extend(event_rows)

        episode_path = os.path.join(LEVEL2_RESULTS_DIR, LEVEL2_EPISODE_LOG_NAMES[task])
        event_path = os.path.join(LEVEL2_RESULTS_DIR, LEVEL2_EVENT_LOG_NAMES[task])
        summary_path = os.path.join(LEVEL2_RESULTS_DIR, LEVEL2_SUMMARY_LOG_NAMES[task])
        summary_rows = summarize_level2(all_rows, task)
        write_csv(episode_path, all_rows, episode_fields_for_task(task))
        write_csv(event_path, all_event_rows, event_fields())
        write_csv(summary_path, summary_rows, summary_fields_for_task(task))
        print(f"Wrote {episode_path}")
        print(f"Wrote {event_path}")
        print(f"Wrote {summary_path}")
        for row in summarize_level2_across_seeds(summary_rows, task):
            print(
                f"{task} {row['method']}: "
                f"success={row['success_rate_mean']}, "
                f"recovery_steps={row['avg_recovery_steps_mean']}, "
                f"collisions_after_event={row['avg_collisions_after_event_mean']}"
            )
