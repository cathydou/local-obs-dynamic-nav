"""Official Level-5 metric collection under local observation."""

import os
from collections import defaultdict

import numpy as np

from benchmark_config import (
    LEVEL2_ADAPTATION_THRESHOLD,
    LEVEL5_AGENT,
    LEVEL5_BASELINE_METHOD,
    LEVEL5_EPISODE_LOG_NAMES,
    LEVEL5_EVENT_LOG_NAMES,
    LEVEL5_EVENT_STEP,
    LEVEL5_FALSE_PERMANENT_HORIZON,
    LEVEL5_INDEPENDENT_ENV_PER_METHOD,
    LEVEL5_MAX_STEPS,
    LEVEL5_METHODS,
    LEVEL5_PLANNING_METHODS,
    LEVEL5_REOPEN_MUST_OCCUR_BEFORE_ARRIVAL,
    LEVEL5_REOPEN_STEP,
    LEVEL5_RESULTS_DIR,
    LEVEL5_RETURN_TO_OLD_PATH_HORIZON,
    LEVEL5_SHELF_AISLE_MAP,
    LEVEL5_SUMMARY_LOG_NAMES,
    LEVEL5_TASK_METRICS,
    LEVEL5_TASKS,
    LEVEL5_UPDATE_GOAL_ON_RESET,
    LEVEL5_REPLAN_TRIGGERS,
    LEVEL5_SIZE,
    LEVEL5_VISUALIZATION,
    episode_seed,
)
from level5_shelf_aisle_env import Level5ShelfAisleEnv
from navigator_interface import NAVIGATOR_REPLAN_TRIGGERS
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

ACTION_DELTAS = ((-1, 0), (1, 0), (0, -1), (0, 1))
DIRECTION_DELTAS = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}


def make_level5_env(seed, task):
    env = Level5ShelfAisleEnv(seed=seed, task=task)
    env.max_steps = LEVEL5_MAX_STEPS
    env.action_space.seed(seed)
    return env


def make_level5_agent(method, env, seed):
    if method not in LEVEL5_METHODS:
        raise ValueError(f"Unknown Level-5 method: {method}")
    if env.size != LEVEL5_SIZE:
        raise ValueError(f"Level-5 caller must pass map size {LEVEL5_SIZE}")
    if LEVEL5_REPLAN_TRIGGERS != NAVIGATOR_REPLAN_TRIGGERS:
        raise RuntimeError("Level-5 replan triggers must match the navigator module")
    agent = make_agent(method, env, seed)
    if method == LEVEL5_AGENT and (
        agent.planning_height != LEVEL5_SIZE or agent.planning_width != LEVEL5_SIZE
    ):
        raise RuntimeError("Level-5 caller must pass the frozen map bounds")
    if hasattr(agent, "adaptation_threshold"):
        agent.adaptation_threshold = LEVEL2_ADAPTATION_THRESHOLD
    return agent


def _uses_local_observation(method):
    return method == LEVEL5_AGENT


def _agent_state(method, observation):
    if _uses_local_observation(method):
        return {
            "position": np.array(observation["position"], copy=True),
            "adjacent": dict(observation["adjacent"]),
        }
    if method != LEVEL5_BASELINE_METHOD:
        raise ValueError(f"Unknown Level-5 method: {method}")
    return np.array(observation["position"], copy=True)


def prepare_level5_episode(env, agent, method, seed):
    observation, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    if hasattr(agent, "begin_episode"):
        agent.begin_episode()
    if LEVEL5_UPDATE_GOAL_ON_RESET and hasattr(agent, "set_goal_position"):
        agent.set_goal_position(env.goal_pos)
    return _agent_state(method, observation)


def _supports_planning(method):
    return method in LEVEL5_PLANNING_METHODS


def _agent_has_planner(agent):
    return hasattr(agent, "query_current_plan") and hasattr(agent, "replan_count")


def _plan_path(agent):
    if not _agent_has_planner(agent):
        return None
    plan = agent.query_current_plan()
    if not plan or not plan.get("found"):
        return None
    return [tuple(int(x) for x in cell) for cell in plan.get("path") or []]


def _occupancy_snapshot(agent):
    if not _agent_has_occupancy(agent):
        return None
    return {
        (tuple(cell), int(action)): status
        for cell, action, status in agent.known_occupancy_edges()
    }


def _position_of(state):
    if isinstance(state, dict):
        return tuple(int(x) for x in state["position"])
    return tuple(int(x) for x in state)


def _target_cell(env, position, action):
    delta = env.ACTIONS[int(action)]
    target = np.array(position) + delta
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


def _observation_shows(observation, cell, cell_state):
    if cell is None or not isinstance(observation, dict):
        return False
    position = tuple(int(x) for x in observation["position"])
    for direction, (delta_row, delta_col) in DIRECTION_DELTAS.items():
        seen = (position[0] + delta_row, position[1] + delta_col)
        if seen == tuple(cell) and observation["adjacent"][direction] == cell_state:
            return True
    return False


def _shelf_edges_snapshot(snapshot):
    if snapshot is None:
        return None
    shelf_edges = {}
    size = len(LEVEL5_SHELF_AISLE_MAP)
    for (cell, action), status in snapshot.items():
        delta_row, delta_col = ACTION_DELTAS[action]
        target = (cell[0] + delta_row, cell[1] + delta_col)
        if (
            0 <= target[0] < size
            and 0 <= target[1] < size
            and LEVEL5_SHELF_AISLE_MAP[target[0]][target[1]] == 1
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


def run_level5_episode(env, agent, method):
    state = _agent_state(method, env.local_observation())
    steps = 0
    collisions_after_event = 0
    collisions_before_first_confirm = 0
    done = False
    supports_planning = _supports_planning(method)
    has_occupancy = _agent_has_occupancy(agent)
    has_planner = supports_planning and _agent_has_planner(agent)

    confirm_block_step = None
    confirmed_by_observation = 0
    confirmed_by_collision = 0
    returned_to_old_path = 0
    treated_permanent_as_temporary = 0
    occupancy_before_event = None
    occupancy_after_event = None
    occupancy_before_event_full = None
    occupancy_after_confirm = None
    saw_detection = False

    reopen_seen = False
    confirm_reopen_step = None
    rediscovered_step = None
    traversed_after_reopen = False
    stale_memory_steps = 0
    horizon_checked = False
    treated_temporary_as_permanent = ""

    replan_count_at_event = 0
    first_replan_after_event = None
    planned_path_avoids_blocked = ""
    planned_path_reuses_reopened = ""
    planned_path_targets_new_goal = ""
    event_seen = False

    while not done and steps < LEVEL5_MAX_STEPS:
        if env._steps + 1 == LEVEL5_EVENT_STEP:
            occupancy_before_event = _shelf_edges_snapshot(_occupancy_snapshot(agent))
            occupancy_before_event_full = _occupancy_snapshot(agent)
            if has_planner:
                replan_count_at_event = int(agent.replan_count)

        replan_count_before_step = int(agent.replan_count) if has_planner else 0
        position = _position_of(state)
        action = agent.select_action(state)
        if action is None:
            break
        action = int(action)
        next_observation, reward, done, _, info = env.step(action)
        next_position = tuple(int(x) for x in env.current_pos)
        collided = next_position == position
        target = _target_cell(env, position, action)
        attempted_blocked_cell = (
            env.blocked_cell is not None and target == env.blocked_cell
        )

        if env._steps > LEVEL5_EVENT_STEP and collided:
            collisions_after_event += 1

        previous_detection = _agent_detection_marker(agent)
        agent.learn(state, action, reward, _agent_state(method, next_observation), done, steps)
        current_detection = _agent_detection_marker(agent)
        if (
            getattr(agent, "env_change_detected", False)
            and current_detection != previous_detection
        ):
            saw_detection = True

        if info.get("goal_changed") and hasattr(agent, "set_goal_position"):
            agent.set_goal_position(env.goal_pos)
            occupancy_after_event = _shelf_edges_snapshot(_occupancy_snapshot(agent))
            if has_planner:
                path = _plan_path(agent)
                planned_path_targets_new_goal = int(
                    path is not None
                    and path[-1] == tuple(int(x) for x in env.goal_pos)
                )

        if env._steps >= LEVEL5_EVENT_STEP:
            event_seen = True
            if has_planner and int(agent.replan_count) > replan_count_before_step:
                if first_replan_after_event is None:
                    first_replan_after_event = env._steps

        if env.blocked_cell is not None:
            seen_blocked = _uses_local_observation(method) and _observation_shows(
                next_observation, env.blocked_cell, "blocked"
            )
            memory_blocked = _cell_has_status(agent, env, env.blocked_cell, BLOCKED)
            collided_with_block = attempted_blocked_cell and collided
            if confirm_block_step is None and (
                seen_blocked or memory_blocked or collided_with_block
            ):
                confirm_block_step = env._steps
                occupancy_after_confirm = _occupancy_snapshot(agent)
                if collided_with_block and not seen_blocked:
                    confirmed_by_collision = 1
                else:
                    confirmed_by_observation = 1
                if (
                    env.task == "permanent_block"
                    and has_planner
                    and planned_path_avoids_blocked == ""
                ):
                    path = _plan_path(agent)
                    planned_path_avoids_blocked = int(
                        path is not None and env.blocked_cell not in path
                    )

            if (
                confirm_block_step is None
                and collided
                and env._steps > LEVEL5_EVENT_STEP
            ):
                collisions_before_first_confirm += 1

            if (
                env.task == "permanent_block"
                and confirm_block_step is not None
                and confirm_block_step < env._steps <= (
                    confirm_block_step + LEVEL5_RETURN_TO_OLD_PATH_HORIZON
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
            seen_free = _uses_local_observation(method) and _observation_shows(
                next_observation, env.blocked_cell, "free"
            )
            if confirm_reopen_step is None and (
                seen_free or _cell_has_status(agent, env, env.blocked_cell, FREE)
            ):
                confirm_reopen_step = env._steps
            moved = next_position != position
            if moved and next_position == env.blocked_cell:
                traversed_after_reopen = True
                if rediscovered_step is None:
                    rediscovered_step = env._steps
                if confirm_reopen_step is None:
                    confirm_reopen_step = env._steps
            if (
                has_planner
                and confirm_reopen_step is not None
                and planned_path_reuses_reopened != 1
            ):
                path = _plan_path(agent)
                if path is not None and env.blocked_cell in path:
                    planned_path_reuses_reopened = 1
                elif planned_path_reuses_reopened == "":
                    planned_path_reuses_reopened = 0
            if has_occupancy:
                stale_memory_steps += _count_stale_edges(env, agent)
            if (
                not horizon_checked
                and env._steps >= LEVEL5_REOPEN_STEP + LEVEL5_FALSE_PERMANENT_HORIZON
            ):
                still_blocked_memory = _cell_has_status(
                    agent, env, env.blocked_cell, BLOCKED
                )
                treated_temporary_as_permanent = int(
                    (not traversed_after_reopen) or still_blocked_memory
                )
                horizon_checked = True

        state = _agent_state(method, next_observation)
        steps += 1

    success = bool(np.array_equal(env.current_pos, env.goal_pos))
    if (
        env.task == "temporary_block"
        and LEVEL5_REOPEN_MUST_OCCUR_BEFORE_ARRIVAL
        and success
        and not reopen_seen
    ):
        raise RuntimeError("Level-5 temporary reopen must occur before arrival")

    recovery_steps = (steps - LEVEL5_EVENT_STEP) if success else ""

    detect_delay = ""
    detect_delay_appear = ""
    detect_delay_reopen = ""
    if env.task == "goal_change":
        detect_delay = 0 if hasattr(agent, "set_goal_position") else ""
        confirmed_by_observation = 0
        confirmed_by_collision = 0
        collisions_before_first_confirm = 0
    elif confirm_block_step is not None:
        delay = confirm_block_step - LEVEL5_EVENT_STEP
        if env.task == "permanent_block":
            detect_delay = delay
        else:
            detect_delay_appear = delay

    if (
        env.task == "temporary_block"
        and confirm_reopen_step is not None
    ):
        detect_delay_reopen = confirm_reopen_step - LEVEL5_REOPEN_STEP

    reopen_rediscovery_steps = ""
    if env.task == "temporary_block" and reopen_seen:
        if rediscovered_step is not None:
            reopen_rediscovery_steps = rediscovered_step - LEVEL5_REOPEN_STEP
        else:
            reopen_rediscovery_steps = steps - LEVEL5_REOPEN_STEP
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
    elif env.task == "permanent_block" and has_occupancy:
        map_retained, _ = _map_retention(
            occupancy_before_event_full, occupancy_after_confirm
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

    replan_count_after_event = ""
    event_to_replan_delay = ""
    if has_planner and event_seen:
        replan_count_after_event = int(agent.replan_count) - int(replan_count_at_event)
        if first_replan_after_event is not None:
            event_to_replan_delay = first_replan_after_event - LEVEL5_EVENT_STEP
    if not has_planner:
        planned_path_avoids_blocked = ""
        planned_path_reuses_reopened = ""
        planned_path_targets_new_goal = ""

    result = {
        "success": int(success),
        "steps": steps,
        "recovery_steps": recovery_steps,
        "collisions_after_event": collisions_after_event,
        "replan_count_after_event": replan_count_after_event,
        "event_to_replan_delay": event_to_replan_delay,
        "confirmed_by_observation": confirmed_by_observation,
        "confirmed_by_collision": confirmed_by_collision,
        "collisions_before_first_confirm": collisions_before_first_confirm,
        "event_step": LEVEL5_EVENT_STEP,
        "goal_pos": tuple(int(x) for x in env.goal_pos),
        "blocked_cell": env.blocked_cell if env.blocked_cell is not None else "",
        "detected_change": int(saw_detection),
    }

    if env.task == "permanent_block":
        result.update({
            "detect_delay": detect_delay,
            "returned_to_old_path": returned_to_old_path,
            "treated_permanent_as_temporary": treated_permanent_as_temporary,
            "planned_path_avoids_blocked": planned_path_avoids_blocked,
            "map_retained": map_retained,
        })
    elif env.task == "temporary_block":
        result.update({
            "detect_delay_appear": detect_delay_appear,
            "detect_delay_reopen": detect_delay_reopen,
            "reopen_rediscovery_steps": reopen_rediscovery_steps,
            "treated_temporary_as_permanent": treated_temporary_as_permanent,
            "stale_memory_steps": (
                stale_memory_steps if has_occupancy and reopen_seen else ""
            ),
            "planned_path_reuses_reopened": planned_path_reuses_reopened,
            "reopen_step": env.reopen_step if env.reopen_step is not None else "",
        })
    else:
        result.update({
            "detect_delay": detect_delay,
            "map_retained": map_retained,
            "treated_goal_change_as_map_failure": treated_goal_change_as_map_failure,
            "planned_path_targets_new_goal": planned_path_targets_new_goal,
            "previous_goal": env.previous_goal if env.previous_goal is not None else "",
        })
    return result


def run_level5_method(method, task, run_seed, num_episodes):
    if not LEVEL5_INDEPENDENT_ENV_PER_METHOD:
        raise RuntimeError("Level-5 protocol requires an independent environment per method")
    seed_everything(run_seed)
    env = make_level5_env(run_seed, task)
    agent = make_level5_agent(method, env, run_seed)
    rows = []
    event_rows = []

    for episode in range(num_episodes):
        current_episode_seed = episode_seed(run_seed, episode)
        prepare_level5_episode(env, agent, method, current_episode_seed)
        result = run_level5_episode(env, agent, method)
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
            "event_step": LEVEL5_EVENT_STEP,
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
    metrics = [
        "recovery_steps",
        "collisions_after_event",
        "replan_count_after_event",
        "event_to_replan_delay",
        "confirmed_by_observation",
        "confirmed_by_collision",
        "collisions_before_first_confirm",
    ]
    for metric in LEVEL5_TASK_METRICS[task]:
        if metric not in metrics:
            metrics.append(metric)
    return metrics


def summarize_level5(rows, task):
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


def summarize_level5_across_seeds(summary_rows, task):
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
        "replan_count_after_event", "event_to_replan_delay",
        "confirmed_by_observation", "confirmed_by_collision",
        "collisions_before_first_confirm",
        "event_step", "goal_pos", "blocked_cell", "detected_change",
    ]
    fields.extend(LEVEL5_TASK_METRICS[task])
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


def rows_equal_level5(left, right):
    if len(left) != len(right):
        return False
    keys = list(left[0].keys()) if left else []
    for first, second in zip(left, right):
        for key in keys:
            if first[key] != second[key]:
                return False
    return True


def run_level5_protocol(methods, seeds, num_episodes, check_reproducibility):
    if LEVEL5_VISUALIZATION:
        raise RuntimeError("Official Level-5 benchmark must run without visualization")

    print("Official Level-5 protocol")
    print(f"  tasks={list(LEVEL5_TASKS)}, methods={list(methods)}")
    print(f"  event_step={LEVEL5_EVENT_STEP}, reopen_step={LEVEL5_REOPEN_STEP}")
    print(f"  max_steps={LEVEL5_MAX_STEPS}, episodes={num_episodes}, seeds={list(seeds)}")

    for task in LEVEL5_TASKS:
        all_rows = []
        all_event_rows = []
        for seed in seeds:
            for method in methods:
                print(f"Running task={task}, method={method}, seed={seed}")
                rows, event_rows = run_level5_method(method, task, seed, num_episodes)
                if check_reproducibility:
                    repeat_rows, repeat_event_rows = run_level5_method(
                        method, task, seed, num_episodes
                    )
                    if (
                        not rows_equal_level5(rows, repeat_rows)
                        or not rows_equal_level5(event_rows, repeat_event_rows)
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

        episode_path = os.path.join(LEVEL5_RESULTS_DIR, LEVEL5_EPISODE_LOG_NAMES[task])
        event_path = os.path.join(LEVEL5_RESULTS_DIR, LEVEL5_EVENT_LOG_NAMES[task])
        summary_path = os.path.join(LEVEL5_RESULTS_DIR, LEVEL5_SUMMARY_LOG_NAMES[task])
        summary_rows = summarize_level5(all_rows, task)
        write_csv(episode_path, all_rows, episode_fields_for_task(task))
        write_csv(event_path, all_event_rows, event_fields())
        write_csv(summary_path, summary_rows, summary_fields_for_task(task))
        print(f"Wrote {episode_path}")
        print(f"Wrote {event_path}")
        print(f"Wrote {summary_path}")
        for row in summarize_level5_across_seeds(summary_rows, task):
            print(
                f"{task} {row['method']}: "
                f"success={row['success_rate_mean']}, "
                f"recovery_steps={row['avg_recovery_steps_mean']}, "
                f"collisions_after_event={row['avg_collisions_after_event_mean']}, "
                f"confirmed_by_observation={row['avg_confirmed_by_observation_mean']}, "
                f"confirmed_by_collision={row['avg_confirmed_by_collision_mean']}"
            )
