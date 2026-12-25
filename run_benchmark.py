"""Official Level-0 headless benchmark runner.

Each method runs in its own environment. Visualization is disabled.
Every episode resets the environment and updates the goal when the
agent uses goal information.
"""

import argparse
import csv
import os
import random
from collections import defaultdict

import numpy as np

from benchmark_config import (
    ABLATION_FLAGS,
    ALPHA,
    CHANGE_FREQUENCY,
    CHANGE_LOG_NAME,
    EPISODE_LOG_NAME,
    EPSILON,
    EPSILON_DECAY,
    EPSILON_MIN,
    GAMMA,
    MAX_STEPS,
    NUM_EPISODES,
    OBSTACLE_RATIO,
    OFFICIAL_METHODS,
    RESULTS_DIR,
    SEEDS,
    SIZE,
    SUMMARY_LOG_NAME,
    UPDATE_GOAL_ON_RESET,
    VISUALIZATION,
    episode_seed,
)
from dynamic_maze_env import DynamicMazeEnv
from global_clear_agent import GlobalClearAgent
from global_clear_plan_agent import GlobalClearPlanAgent
from occupancy_map import BLOCKED, FREE
from local_obs_occupancy_plan_agent import LocalObsOccupancyPlanAgent
from occupancy_plan_agent import OccupancyPlanAgent
from occupancy_reflection_agent import OccupancyReflectionAgent
from q_learning_agent import GoalQLearningAgent, QLearningAgent
from reflection_agent import ReflectionAgent
from static_wall_memory_agent import StaticWallMemoryAgent


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)


def make_env(seed):
    env = DynamicMazeEnv(
        size=SIZE,
        obstacle_ratio=OBSTACLE_RATIO,
        change_frequency=CHANGE_FREQUENCY,
        seed=seed,
    )
    env.max_steps = MAX_STEPS
    env.action_space.seed(seed)
    return env


def apply_core_hyperparameters(agent):
    agent.alpha = ALPHA
    agent.gamma = GAMMA
    agent.epsilon = EPSILON
    agent.epsilon_min = EPSILON_MIN
    agent.epsilon_decay = EPSILON_DECAY


def make_agent(method, env, seed):
    seed_everything(seed)
    if method == "qlearning":
        agent = QLearningAgent(env.action_space)
    elif method == "goal_qlearning":
        agent = GoalQLearningAgent(env.action_space)
    elif method in ABLATION_FLAGS:
        agent = ReflectionAgent(env.action_space, **ABLATION_FLAGS[method])
        agent.confidence_threshold = 0.25
        agent.adaptation_threshold = 0.45
    elif method == "static_wall_memory":
        agent = StaticWallMemoryAgent(env.action_space)
        agent.confidence_threshold = 0.25
        agent.adaptation_threshold = 0.45
    elif method == "local_occupancy":
        agent = OccupancyReflectionAgent(env.action_space, env.size, env.size)
        agent.confidence_threshold = 0.25
        agent.adaptation_threshold = 0.45
    elif method == "local_occupancy_plan":
        agent = OccupancyPlanAgent(env.action_space, env.size, env.size)
        agent.confidence_threshold = 0.25
        agent.adaptation_threshold = 0.45
    elif method == "local_obs_occupancy_plan":
        agent = LocalObsOccupancyPlanAgent(env.action_space, env.size, env.size)
        agent.confidence_threshold = 0.25
        agent.adaptation_threshold = 0.45
    elif method == "global_clear":
        agent = GlobalClearAgent(env.action_space, env.size, env.size)
        agent.confidence_threshold = 0.25
        agent.adaptation_threshold = 0.45
    elif method == "global_clear_plan":
        agent = GlobalClearPlanAgent(env.action_space, env.size, env.size)
        agent.confidence_threshold = 0.25
        agent.adaptation_threshold = 0.45
    else:
        raise ValueError(f"Unknown method: {method}")

    apply_core_hyperparameters(agent)
    agent.np_random = np.random.default_rng(seed)
    env.action_space.seed(seed)
    return agent


def prepare_episode(env, agent, seed):
    state, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    if hasattr(agent, "begin_episode"):
        agent.begin_episode()
    if UPDATE_GOAL_ON_RESET and hasattr(agent, "set_goal_position"):
        agent.set_goal_position(env.goal_pos)
    return np.array(state, copy=True)


def _agent_detection_marker(agent):
    if hasattr(agent, "last_env_change_step") and hasattr(agent, "env_change_detected"):
        return agent.last_env_change_step
    return None


def _agent_has_occupancy(agent):
    return hasattr(agent, "known_occupancy_edges") and hasattr(agent, "query_occupancy")


def _cell_key(state):
    return tuple(int(x) for x in state)


def _true_edge_blocked(env, cell, action):
    delta = env.ACTIONS[int(action)]
    target = np.array(cell) + delta
    if (target < 0).any() or (target >= env.size).any():
        return True
    return bool(env.maze[tuple(int(x) for x in target)] == 1)


def _incoming_edges(env, cell):
    edges = []
    row, col = cell
    for action, delta in env.ACTIONS.items():
        neighbor = (row - int(delta[0]), col - int(delta[1]))
        if 0 <= neighbor[0] < env.size and 0 <= neighbor[1] < env.size:
            edges.append((neighbor, int(action)))
    return edges


def _count_stale_edges(env, agent):
    stale = 0
    for cell, action, status in agent.known_occupancy_edges():
        truth_blocked = _true_edge_blocked(env, cell, action)
        if status == FREE and truth_blocked:
            stale += 1
        elif status == BLOCKED and not truth_blocked:
            stale += 1
    return stale


def _flipped_cells(maze_before, maze_after):
    changed = np.argwhere(maze_before != maze_after)
    opened = []
    closed = []
    for row, col in changed:
        cell = (int(row), int(col))
        if maze_after[cell] == 0:
            opened.append(cell)
        else:
            closed.append(cell)
    return opened, closed


def _mean_or_blank(values):
    if not values:
        return ""
    return float(np.mean(values))


def _match_detection(change_step, next_change_step, detection_steps):
    for detect_step in detection_steps:
        if detect_step <= change_step:
            continue
        if next_change_step is not None and detect_step > next_change_step:
            break
        return 1, detect_step - change_step
    return 0, ""


def build_change_events(env, success, episode_steps, collision_steps, detection_steps):
    change_steps = [
        step for step in env.change_steps
        if not (success and step >= episode_steps)
    ]
    events = []
    for index, change_step in enumerate(change_steps):
        next_change_step = change_steps[index + 1] if index + 1 < len(change_steps) else None
        recovered = int(success)
        steps_to_next_success = (episode_steps - change_step) if success else ""
        collisions_after_change = sum(1 for step in collision_steps if step > change_step)
        detected_change, detect_delay = _match_detection(
            change_step, next_change_step, detection_steps
        )
        events.append({
            "change_index": index,
            "change_step": change_step,
            "recovered": recovered,
            "steps_to_next_success": steps_to_next_success,
            "collisions_after_change": collisions_after_change,
            "detected_change": detected_change,
            "detect_delay": detect_delay,
        })
    return events


def summarize_change_events(events, supports_detection):
    if not events:
        return {
            "env_changes": 0,
            "recovery_rate": "",
            "avg_steps_to_recovery": "",
            "avg_collisions_after_change": "",
            "detection_rate": "",
            "avg_detect_delay": "",
        }

    recovered_steps = [
        event["steps_to_next_success"]
        for event in events
        if event["recovered"] and event["steps_to_next_success"] != ""
    ]
    detected = [event for event in events if event["detected_change"]]
    delays = [event["detect_delay"] for event in detected]
    return {
        "env_changes": len(events),
        "recovery_rate": float(np.mean([event["recovered"] for event in events])),
        "avg_steps_to_recovery": float(np.mean(recovered_steps)) if recovered_steps else "",
        "avg_collisions_after_change": float(
            np.mean([event["collisions_after_change"] for event in events])
        ),
        "detection_rate": float(np.mean([event["detected_change"] for event in events]))
        if supports_detection else "",
        "avg_detect_delay": float(np.mean(delays)) if supports_detection and delays else "",
    }


def run_episode(env, agent, max_steps):
    state = np.array(env.current_pos, copy=True)
    episode_reward = 0.0
    steps = 0
    collisions = 0
    collision_steps = []
    detection_steps = []
    done = False
    supports_detection = bool(getattr(agent, "use_change_detection", False))
    has_occupancy = _agent_has_occupancy(agent)
    collision_edge_counts = defaultdict(int)
    repeated_collision_same_edge = 0
    stale_memory_steps = 0
    pending_reopens = {}
    reopen_rediscovery_steps = []
    conflict_update_sizes = []

    while not done and steps < max_steps:
        action = int(agent.select_action(state))
        maze_before = np.array(env.maze, copy=True)
        next_state, reward, done, _, _ = env.step(action)
        collided = bool(reward <= env.COLLISION_PENALTY)
        if collided:
            collisions += 1
            collision_steps.append(env._steps)
            edge = (_cell_key(state), action)
            collision_edge_counts[edge] += 1
            if collision_edge_counts[edge] > 1:
                repeated_collision_same_edge += 1

        if env.last_change_step == env._steps:
            opened, _closed = _flipped_cells(maze_before, env.maze)
            if has_occupancy:
                for cell in opened:
                    for neighbor, incoming_action in _incoming_edges(env, cell):
                        if agent.query_occupancy(neighbor, incoming_action) == BLOCKED:
                            pending_reopens[(neighbor, incoming_action)] = env._steps

        previous_detection = _agent_detection_marker(agent)
        agent.learn(state, action, reward, next_state, done, steps)
        current_detection = _agent_detection_marker(agent)
        if (
            supports_detection
            and agent.env_change_detected
            and current_detection != previous_detection
        ):
            detection_steps.append(env._steps)

        if has_occupancy:
            update = getattr(agent, "last_occupancy_update", None)
            if update and update.get("conflict"):
                conflict_update_sizes.append(len(update.get("updated", [])))

            resolved = []
            for edge, reopen_step in pending_reopens.items():
                neighbor, incoming_action = edge
                if agent.query_occupancy(neighbor, incoming_action) == FREE:
                    reopen_rediscovery_steps.append(env._steps - reopen_step)
                    resolved.append(edge)
                elif _true_edge_blocked(env, neighbor, incoming_action):
                    resolved.append(edge)
            for edge in resolved:
                pending_reopens.pop(edge, None)

            stale_memory_steps += _count_stale_edges(env, agent)

        state = np.array(next_state, copy=True)
        episode_reward += reward
        steps += 1

    if has_occupancy:
        for reopen_step in pending_reopens.values():
            reopen_rediscovery_steps.append(steps - reopen_step)

    success = bool(np.array_equal(state, env.goal_pos))
    change_events = build_change_events(
        env, success, steps, collision_steps, detection_steps
    )
    change_summary = summarize_change_events(change_events, supports_detection)
    return {
        "success": int(success),
        "steps": steps,
        "reward": episode_reward,
        "collisions": collisions,
        "environment_updates": env.episode_data["environment_updates"],
        "goal_pos": tuple(int(x) for x in env.goal_pos),
        **change_summary,
        "repeated_collision_same_edge": repeated_collision_same_edge,
        "stale_memory_steps": stale_memory_steps if has_occupancy else "",
        "reopen_rediscovery_steps": (
            _mean_or_blank(reopen_rediscovery_steps) if has_occupancy else ""
        ),
        "memory_updates_local": (
            _mean_or_blank(conflict_update_sizes) if has_occupancy else ""
        ),
        "change_events": change_events,
    }


def run_method(method, run_seed, num_episodes):
    seed_everything(run_seed)
    env = make_env(run_seed)
    agent = make_agent(method, env, run_seed)
    rows = []
    change_rows = []

    for episode in range(num_episodes):
        current_episode_seed = episode_seed(run_seed, episode)
        prepare_episode(env, agent, current_episode_seed)
        result = run_episode(env, agent, MAX_STEPS)
        change_events = result.pop("change_events")
        rows.append({
            "method": method,
            "seed": run_seed,
            "episode": episode,
            "episode_seed": current_episode_seed,
            **result,
        })
        for event in change_events:
            change_rows.append({
                "method": method,
                "seed": run_seed,
                "episode": episode,
                "episode_seed": current_episode_seed,
                **event,
            })

    env.close()
    return rows, change_rows


def summarize(rows, change_rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["seed"])].append(row)

    changes_grouped = defaultdict(list)
    for row in change_rows:
        changes_grouped[(row["method"], row["seed"])].append(row)

    summary = []
    for (method, seed), items in grouped.items():
        changes = changes_grouped[(method, seed)]
        recovered_steps = [
            change["steps_to_next_success"]
            for change in changes
            if change["recovered"] and change["steps_to_next_success"] != ""
        ]
        detected = [change for change in changes if change["detected_change"]]
        supports_detection = (
            method != "reflection_no_change_detection"
            and method not in ("qlearning", "goal_qlearning")
        )
        summary.append({
            "method": method,
            "seed": seed,
            "episodes": len(items),
            "success_rate": float(np.mean([item["success"] for item in items])),
            "avg_steps": float(np.mean([item["steps"] for item in items])),
            "avg_reward": float(np.mean([item["reward"] for item in items])),
            "avg_collisions": float(np.mean([item["collisions"] for item in items])),
            "avg_env_changes": float(np.mean([item["env_changes"] for item in items])),
            "recovery_rate": float(np.mean([change["recovered"] for change in changes]))
            if changes else "",
            "avg_steps_to_recovery": float(np.mean(recovered_steps)) if recovered_steps else "",
            "avg_collisions_after_change": float(
                np.mean([change["collisions_after_change"] for change in changes])
            ) if changes else "",
            "detection_rate": float(np.mean([change["detected_change"] for change in changes]))
            if supports_detection and changes else "",
            "avg_detect_delay": float(np.mean([change["detect_delay"] for change in detected]))
            if supports_detection and detected else "",
            "avg_repeated_collision_same_edge": float(
                np.mean([item["repeated_collision_same_edge"] for item in items])
            ),
            "avg_stale_memory_steps": _mean_optional(
                [item["stale_memory_steps"] for item in items]
            ),
            "avg_reopen_rediscovery_steps": _mean_optional(
                [item["reopen_rediscovery_steps"] for item in items]
            ),
            "avg_memory_updates_local": _mean_optional(
                [item["memory_updates_local"] for item in items]
            ),
        })
    return summary


def _mean_optional(values):
    numeric = [value for value in values if value != ""]
    if not numeric:
        return ""
    return float(np.mean(numeric))


def _std_optional(values):
    numeric = [value for value in values if value != ""]
    if len(numeric) < 2:
        return ""
    return float(np.std(numeric, ddof=1))


def summarize_across_seeds(summary_rows):
    grouped = defaultdict(list)
    for row in summary_rows:
        grouped[row["method"]].append(row)

    overall = []
    metric_names = (
        "success_rate",
        "avg_steps",
        "avg_collisions",
        "avg_steps_to_recovery",
        "avg_collisions_after_change",
        "recovery_rate",
        "detection_rate",
        "avg_detect_delay",
        "avg_repeated_collision_same_edge",
        "avg_stale_memory_steps",
        "avg_reopen_rediscovery_steps",
        "avg_memory_updates_local",
    )
    for method, items in grouped.items():
        row = {"method": method, "seeds": len(items)}
        for metric in metric_names:
            values = [item[metric] for item in items]
            row[f"{metric}_mean"] = _mean_optional(values)
            row[f"{metric}_std"] = _std_optional(values)
        overall.append(row)
    return overall


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def rows_equal(left, right):
    if len(left) != len(right):
        return False
    keys = (
        "method", "seed", "episode", "success", "steps", "reward", "collisions",
        "environment_updates", "env_changes", "recovery_rate",
        "avg_steps_to_recovery", "avg_collisions_after_change",
        "detection_rate", "avg_detect_delay",
        "repeated_collision_same_edge", "stale_memory_steps",
        "reopen_rediscovery_steps", "memory_updates_local",
    )
    for a, b in zip(left, right):
        for key in keys:
            if a[key] != b[key]:
                return False
    return True


def _format_metric(value):
    if value == "":
        return "n/a"
    return f"{float(value):.1f}"


def _format_mean_std(mean, std):
    if mean == "":
        return "n/a"
    if std == "":
        return f"{mean:.3f}"
    return f"{mean:.3f} ± {std:.3f}"


def parse_args():
    parser = argparse.ArgumentParser(description="Official Level-0 benchmark")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--check-reproducibility", action="store_true")
    parser.add_argument("--level2", action="store_true")
    parser.add_argument("--level3", action="store_true")
    parser.add_argument("--level5", action="store_true")
    parser.add_argument("--generality", action="store_true")
    parser.add_argument("--hard", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    chosen = [
        flag
        for flag in (args.level2, args.level3, args.level5, args.generality, args.hard)
        if flag
    ]
    if len(chosen) > 1:
        raise RuntimeError(
            "Choose only one of --level2, --level3, --level5, --generality, or --hard"
        )
    if args.hard:
        from benchmark_config import (
            HARD_METHODS,
            HARD_NUM_EPISODES,
            HARD_OFFICIAL_ENTRY,
            HARD_SEEDS,
        )
        from hard_check import run_hard_protocol

        if HARD_OFFICIAL_ENTRY != "run_benchmark.py":
            raise RuntimeError("Hard-check official entry must stay run_benchmark.py")
        run_hard_protocol(
            methods=args.methods or list(HARD_METHODS),
            seeds=args.seeds or list(HARD_SEEDS),
            num_episodes=args.episodes or HARD_NUM_EPISODES,
            check_reproducibility=args.check_reproducibility,
        )
        return
    if args.generality:
        from benchmark_config import (
            CHECK_METHODS,
            CHECK_NUM_EPISODES,
            CHECK_SEEDS,
        )
        from generality_check import run_generality_protocol

        run_generality_protocol(
            methods=args.methods or list(CHECK_METHODS),
            seeds=args.seeds or list(CHECK_SEEDS),
            num_episodes=args.episodes or CHECK_NUM_EPISODES,
            check_reproducibility=args.check_reproducibility,
        )
        return
    if args.level5:
        from benchmark_config import (
            LEVEL5_METHODS,
            LEVEL5_NUM_EPISODES,
            LEVEL5_SEEDS,
        )
        from level5_benchmark import run_level5_protocol

        run_level5_protocol(
            methods=args.methods or list(LEVEL5_METHODS),
            seeds=args.seeds or list(LEVEL5_SEEDS),
            num_episodes=args.episodes or LEVEL5_NUM_EPISODES,
            check_reproducibility=args.check_reproducibility,
        )
        return

    if args.level3:
        from benchmark_config import (
            LEVEL3_METHODS,
            LEVEL3_NUM_EPISODES,
            LEVEL3_SEEDS,
        )
        from level3_benchmark import run_level3_protocol

        run_level3_protocol(
            methods=args.methods or list(LEVEL3_METHODS),
            seeds=args.seeds or list(LEVEL3_SEEDS),
            num_episodes=args.episodes or LEVEL3_NUM_EPISODES,
            check_reproducibility=args.check_reproducibility,
        )
        return

    if args.level2:
        from benchmark_config import (
            LEVEL2_METHODS,
            LEVEL2_NUM_EPISODES,
            LEVEL2_SEEDS,
        )
        from level2_benchmark import run_level2_protocol

        run_level2_protocol(
            methods=args.methods or list(LEVEL2_METHODS),
            seeds=args.seeds or list(LEVEL2_SEEDS),
            num_episodes=args.episodes or LEVEL2_NUM_EPISODES,
            check_reproducibility=args.check_reproducibility,
        )
        return

    if VISUALIZATION:
        raise RuntimeError("Official Level-0 benchmark must run without visualization")

    args.methods = args.methods or list(OFFICIAL_METHODS)
    args.seeds = args.seeds or list(SEEDS)
    args.episodes = args.episodes or NUM_EPISODES
    all_rows = []
    all_change_rows = []

    print("Official Level-0 protocol")
    print(f"  size={SIZE}, obstacle_ratio={OBSTACLE_RATIO}, change_frequency={CHANGE_FREQUENCY}")
    print(f"  max_steps={MAX_STEPS}, episodes={args.episodes}, seeds={args.seeds}")
    print(f"  methods={args.methods}, visualization={VISUALIZATION}")

    for seed in args.seeds:
        for method in args.methods:
            print(f"Running method={method}, seed={seed}")
            rows, change_rows = run_method(method, seed, args.episodes)
            if args.check_reproducibility:
                repeat_rows, repeat_change_rows = run_method(method, seed, args.episodes)
                if not rows_equal(rows, repeat_rows) or change_rows != repeat_change_rows:
                    raise RuntimeError(
                        f"Reproducibility check failed for method={method}, seed={seed}"
                    )
                print(f"  reproducibility check passed for method={method}, seed={seed}")
            all_rows.extend(rows)
            all_change_rows.extend(change_rows)

    episode_fields = [
        "method", "seed", "episode", "episode_seed", "success", "steps",
        "reward", "collisions", "environment_updates", "goal_pos",
        "env_changes", "recovery_rate", "avg_steps_to_recovery",
        "avg_collisions_after_change", "detection_rate", "avg_detect_delay",
        "repeated_collision_same_edge", "stale_memory_steps",
        "reopen_rediscovery_steps", "memory_updates_local",
    ]
    change_fields = [
        "method", "seed", "episode", "episode_seed", "change_index",
        "change_step", "recovered", "steps_to_next_success",
        "collisions_after_change", "detected_change", "detect_delay",
    ]
    summary_fields = [
        "method", "seed", "episodes", "success_rate", "avg_steps",
        "avg_reward", "avg_collisions", "avg_env_changes", "recovery_rate",
        "avg_steps_to_recovery", "avg_collisions_after_change",
        "detection_rate", "avg_detect_delay",
        "avg_repeated_collision_same_edge", "avg_stale_memory_steps",
        "avg_reopen_rediscovery_steps", "avg_memory_updates_local",
    ]
    episode_path = os.path.join(RESULTS_DIR, EPISODE_LOG_NAME)
    change_path = os.path.join(RESULTS_DIR, CHANGE_LOG_NAME)
    summary_path = os.path.join(RESULTS_DIR, SUMMARY_LOG_NAME)
    summary_rows = summarize(all_rows, all_change_rows)
    write_csv(episode_path, all_rows, episode_fields)
    write_csv(change_path, all_change_rows, change_fields)
    write_csv(summary_path, summary_rows, summary_fields)

    print(f"Wrote {episode_path}")
    print(f"Wrote {change_path}")
    print(f"Wrote {summary_path}")
    for row in summary_rows:
        print(
            f"{row['method']} seed={row['seed']}: "
            f"success_rate={row['success_rate']:.3f}, "
            f"avg_steps={row['avg_steps']:.1f}, "
            f"avg_collisions={row['avg_collisions']:.1f}, "
            f"recovery_steps={_format_metric(row['avg_steps_to_recovery'])}, "
            f"collisions_after_change={_format_metric(row['avg_collisions_after_change'])}, "
            f"repeated_collision_same_edge={_format_metric(row['avg_repeated_collision_same_edge'])}, "
            f"stale_memory_steps={_format_metric(row['avg_stale_memory_steps'])}, "
            f"reopen_rediscovery_steps={_format_metric(row['avg_reopen_rediscovery_steps'])}, "
            f"memory_updates_local={_format_metric(row['avg_memory_updates_local'])}"
        )

    print("Across-seed mean ± std")
    for row in summarize_across_seeds(summary_rows):
        print(
            f"{row['method']}: "
            f"success={_format_mean_std(row['success_rate_mean'], row['success_rate_std'])}, "
            f"steps={_format_mean_std(row['avg_steps_mean'], row['avg_steps_std'])}, "
            f"collisions={_format_mean_std(row['avg_collisions_mean'], row['avg_collisions_std'])}, "
            f"recovery_steps={_format_mean_std(row['avg_steps_to_recovery_mean'], row['avg_steps_to_recovery_std'])}, "
            f"collisions_after_change={_format_mean_std(row['avg_collisions_after_change_mean'], row['avg_collisions_after_change_std'])}, "
            f"repeated_collision_same_edge={_format_mean_std(row['avg_repeated_collision_same_edge_mean'], row['avg_repeated_collision_same_edge_std'])}, "
            f"stale_memory_steps={_format_mean_std(row['avg_stale_memory_steps_mean'], row['avg_stale_memory_steps_std'])}, "
            f"reopen_rediscovery_steps={_format_mean_std(row['avg_reopen_rediscovery_steps_mean'], row['avg_reopen_rediscovery_steps_std'])}, "
            f"memory_updates_local={_format_mean_std(row['avg_memory_updates_local_mean'], row['avg_memory_updates_local_std'])}"
        )


if __name__ == "__main__":
    main()
