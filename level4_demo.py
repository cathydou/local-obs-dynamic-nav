"""Level-4 demonstration runner.

Copied from the Level-3 episode loop, then reduced to a demonstration
runner. The visual demo uses local four-neighborhood observation and
lets the viewer toggle true-map cells. The agent still reads only its
occupancy map and current plan. Official Level-3 numbers still come
from run_benchmark.py --level3.
"""

import numpy as np
import pygame

from benchmark_config import (
    LEVEL2_ADAPTATION_THRESHOLD,
    LEVEL4_AGENT,
    LEVEL4_CONNECT_EPISODES_PER_TASK,
    LEVEL4_CONNECT_SEED,
    LEVEL4_DISPLAYS,
    LEVEL4_EVENT_STEP,
    LEVEL4_LOG_EVENTS,
    LEVEL4_MAX_STEPS,
    LEVEL4_MEMORY_SOURCE,
    LEVEL4_PLAN_SOURCE,
    LEVEL4_REOPEN_CONFIRM_AGE,
    LEVEL4_REOPEN_DEMO_TIMING_FROZEN,
    LEVEL4_REOPEN_MUST_OCCUR_BEFORE_ARRIVAL,
    LEVEL4_REOPEN_STEP,
    LEVEL4_TEMPORARY_SHORTCUT_RECOVERY,
    LEVEL4_TASKS,
    LEVEL4_UPDATE_GOAL_ON_RESET,
    LEVEL4_VISUALIZATION,
    episode_seed,
)
from level4_shelf_aisle_env import Level4ShelfAisleEnv
from level4_visualization import Level4Visualization
from local_obs_occupancy_plan_agent import LocalObsOccupancyPlanAgent
from navigator_interface import NAVIGATOR_VISIBLE_DIRECTIONS
from occupancy_map import ACTION_DELTA, BLOCKED, DIRECTION_ACTION, FREE, UNKNOWN
from run_benchmark import make_agent, seed_everything


def make_level4_env(seed, task):
    env = Level4ShelfAisleEnv(seed=seed, task=task)
    env.max_steps = LEVEL4_MAX_STEPS
    env.action_space.seed(seed)
    return env


def make_level4_agent(env, seed):
    agent = make_agent(LEVEL4_AGENT, env, seed)
    if hasattr(agent, "adaptation_threshold"):
        agent.adaptation_threshold = LEVEL2_ADAPTATION_THRESHOLD
    if env.task == "temporary_block" and hasattr(agent, "reopen_confirm_age"):
        agent.reopen_confirm_age = LEVEL4_REOPEN_CONFIRM_AGE
    return agent


def make_level4_interactive_agent(env):
    return LocalObsOccupancyPlanAgent(env.action_space, env.size, env.size)


def demo_local_observation(env):
    """Build the four-neighborhood observation. Do not include the maze."""
    position = np.array(env.current_pos, copy=True)
    row, col = int(position[0]), int(position[1])
    adjacent = {}
    for direction in NAVIGATOR_VISIBLE_DIRECTIONS:
        action = DIRECTION_ACTION[direction]
        delta_row, delta_col = ACTION_DELTA[action]
        next_row, next_col = row + delta_row, col + delta_col
        if not (0 <= next_row < env.size and 0 <= next_col < env.size):
            adjacent[direction] = "off_map"
        elif int(env.maze[next_row, next_col]) == 1:
            adjacent[direction] = "blocked"
        else:
            adjacent[direction] = "free"
    return {"position": position, "adjacent": adjacent}


def true_map_cell_from_mouse(viz, mouse_pos):
    mouse_x, mouse_y = mouse_pos
    left = viz.panel_lefts[0]
    top = viz.panel_top
    if mouse_x < left or mouse_y < top:
        return None
    col = (mouse_x - left) // viz.cell_size
    row = (mouse_y - top) // viz.cell_size
    if 0 <= row < viz.grid_size and 0 <= col < viz.grid_size:
        return (int(row), int(col))
    return None


def toggle_demo_cell(env, cell):
    if cell is None:
        return False
    agent_cell = tuple(int(x) for x in env.current_pos)
    goal_cell = tuple(int(x) for x in env.goal_pos)
    if cell == agent_cell or cell == goal_cell:
        return False
    env.maze[cell] = 0 if int(env.maze[cell]) == 1 else 1
    if int(env.maze[cell]) == 1:
        env.obstacle_positions.add(cell)
    else:
        env.obstacle_positions.discard(cell)
    return True


def handle_interactive_events(viz, env):
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            viz.running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                viz.paused = not viz.paused
            elif event.key == pygame.K_ESCAPE:
                viz.running = False
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            toggle_demo_cell(env, true_map_cell_from_mouse(viz, event.pos))
    return viz.running


def interactive_env_step(env, action):
    """Move with Level-4 collision rules. Mouse toggles replace scheduled events."""
    env._steps += 1
    direction = env.ACTIONS[int(action)]
    next_pos = env.current_pos + direction
    info = env._step_info()

    if (next_pos < 0).any() or (next_pos >= env.size).any():
        return demo_local_observation(env), env.COLLISION_PENALTY, False, {}, info
    if int(env.maze[tuple(next_pos)]) == 1:
        return demo_local_observation(env), env.COLLISION_PENALTY, False, {}, info

    env.current_pos = next_pos
    reached_goal = np.array_equal(env.current_pos, env.goal_pos)
    done = reached_goal or env._steps >= env.max_steps
    env.previous_pos = env.current_pos.copy()
    reward = env.GOAL_REWARD if reached_goal else env.STEP_PENALTY
    return demo_local_observation(env), reward, done, {}, info


def prepare_level4_episode(env, agent, seed):
    state, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    if hasattr(agent, "begin_episode"):
        agent.begin_episode()
    if LEVEL4_UPDATE_GOAL_ON_RESET and hasattr(agent, "set_goal_position"):
        agent.set_goal_position(env.goal_pos)
    return np.array(state, copy=True)


def read_agent_occupancy(agent):
    if LEVEL4_MEMORY_SOURCE != "agent_occupancy_map_only":
        raise RuntimeError("Level-4 demo must read the agent occupancy map only")
    if not hasattr(agent, "known_occupancy_edges"):
        raise RuntimeError("Level-4 agent must expose occupancy edges")
    return [
        (tuple(cell), int(action), status)
        for cell, action, status in agent.known_occupancy_edges()
    ]


def read_agent_plan(agent):
    if LEVEL4_PLAN_SOURCE != "agent_current_plan_only":
        raise RuntimeError("Level-4 demo must read the agent current plan only")
    if not hasattr(agent, "query_current_plan"):
        raise RuntimeError("Level-4 agent must expose the current plan")
    plan = agent.query_current_plan()
    if not plan or not plan.get("found"):
        return None
    return {
        "path": [tuple(int(x) for x in cell) for cell in plan.get("path") or []],
        "next_action": plan.get("next_action"),
        "goal": tuple(int(x) for x in plan.get("goal")),
    }


def _edge_enters_cell(cell, action, target):
    delta_row, delta_col = ACTION_DELTA[int(action)]
    entered = (int(cell[0]) + delta_row, int(cell[1]) + delta_col)
    return entered == tuple(int(x) for x in target)


def occupancy_counts(edges):
    counts = {UNKNOWN: 0, FREE: 0, BLOCKED: 0}
    for _cell, _action, status in edges:
        counts[status] = counts.get(status, 0) + 1
    return counts


def current_blocked_cell(env):
    if env.blocked_cell is None:
        return None
    blocked = tuple(int(x) for x in env.blocked_cell)
    if env.maze[blocked] != 1:
        return None
    return blocked


def demo_status_lines(env, steps):
    blocked = current_blocked_cell(env)
    return [
        f"task={env.task}",
        f"step={steps}",
        f"goal={tuple(int(x) for x in env.goal_pos)}",
        f"blocked={blocked if blocked is not None else '-'}",
        f"reopened={int(bool(env.reopened))}",
    ]


def _format_edges(edges):
    return ",".join(
        f"{tuple(int(x) for x in cell)}:{int(action)}:{status}"
        for cell, action, status in edges
    )


def _format_path(path):
    if not path:
        return "[]"
    return "[" + ",".join(str(tuple(int(x) for x in cell)) for cell in path) + "]"


class Level4DemoLog:
    """Print the frozen Level-4 demo events from the running episode."""

    def __init__(self, task):
        if tuple(LEVEL4_LOG_EVENTS) != (
            "change_detected",
            "memory_updated",
            "replanned",
            "arrived",
        ):
            raise RuntimeError("Level-4 demo log events do not match the frozen set")
        self.task = task
        self.events = []
        self.logged_replan_count = 0
        self.change_detected = False
        self.arrived = False

    def note_replan(self, step, agent):
        count = int(getattr(agent, "replan_count", 0))
        if count <= self.logged_replan_count:
            return
        triggers = ()
        if hasattr(agent, "query_last_replan_triggers"):
            triggers = tuple(agent.query_last_replan_triggers() or ())
        plan = read_agent_plan(agent)
        path = list(plan["path"]) if plan else []
        self._emit(
            "replanned",
            step,
            triggers=",".join(triggers),
            path=_format_path(path),
            path_list=path,
            goal=plan["goal"] if plan else "",
        )
        self.logged_replan_count = count

    def note_memory(self, step, agent):
        update = getattr(agent, "last_occupancy_update", None) or {}
        edges = [
            (tuple(int(x) for x in cell), int(action), status)
            for cell, action, status in update.get("updated") or []
        ]
        if not edges:
            return
        self._emit(
            "memory_updated",
            step,
            edges=_format_edges(edges),
            edge_list=edges,
        )

    def note_change(self, step, env, agent):
        if self.change_detected or step < LEVEL4_EVENT_STEP:
            return
        if env.task == "goal_change" and env.goal_changed:
            self.change_detected = True
            self._emit(
                "change_detected",
                step,
                kind="goal_change",
                goal=tuple(int(x) for x in env.goal_pos),
            )
            return
        if env.blocked_cell is None:
            return
        blocked = tuple(int(x) for x in env.blocked_cell)
        confirmed = any(
            status == BLOCKED
            and (
                tuple(cell) == blocked
                or _edge_enters_cell(cell, action, blocked)
            )
            for cell, action, status in read_agent_occupancy(agent)
        )
        if not confirmed:
            return
        self.change_detected = True
        self._emit("change_detected", step, kind="blocked", cell=blocked)

    def note_arrival(self, step, env, state):
        if self.arrived:
            return
        if not np.array_equal(state, env.goal_pos):
            return
        self.arrived = True
        self._emit(
            "arrived",
            step,
            goal=tuple(int(x) for x in env.goal_pos),
        )

    def _emit(self, name, step, **fields):
        if name not in LEVEL4_LOG_EVENTS:
            raise RuntimeError(f"Unknown Level-4 log event: {name}")
        record = {"event": name, "step": int(step), "task": self.task}
        record.update(fields)
        self.events.append(record)
        details = " ".join(
            f"{key}={value}"
            for key, value in fields.items()
            if key not in ("edge_list", "path_list")
        )
        print(f"{name} step={step} task={self.task} {details}".rstrip())


def note_shortcut_recovery(env, agent, recovery):
    if env.task != "temporary_block" or env.blocked_cell is None:
        return
    blocked = tuple(int(x) for x in env.blocked_cell)
    if env.reopened and tuple(int(x) for x in env.current_pos) == blocked:
        recovery["visited_reopened"] = True
    plan = read_agent_plan(agent)
    if env.reopened and plan and blocked in plan["path"]:
        recovery["plan_reused"] = True
    if env.reopened and any(
        status == FREE
        and (
            tuple(cell) == blocked
            or _edge_enters_cell(cell, action, blocked)
        )
        for cell, action, status in read_agent_occupancy(agent)
    ):
        recovery["confirmed_free"] = True


def assert_temporary_shortcut_recovery(env, recovery):
    if env.task != "temporary_block" or not LEVEL4_TEMPORARY_SHORTCUT_RECOVERY:
        return
    if not recovery["visited_reopened"]:
        raise RuntimeError("Level-4 temporary_block never returned to the reopened cell")
    if not recovery["confirmed_free"]:
        raise RuntimeError("Level-4 temporary_block never confirmed the reopened cell free")
    if not recovery["plan_reused"]:
        raise RuntimeError("Level-4 temporary_block never replanned through the reopened shortcut")


def record_level4_step(log, env, agent, state):
    step = int(env._steps)
    log.note_change(step, env, agent)
    log.note_memory(step, agent)
    log.note_replan(step, agent)
    log.note_arrival(step, env, state)


def assert_level4_log(log, env):
    seen = {event["event"] for event in log.events}
    missing = [name for name in LEVEL4_LOG_EVENTS if name not in seen]
    if missing:
        raise RuntimeError(f"Level-4 demo log missing {missing}")

    changes = [event for event in log.events if event["event"] == "change_detected"]
    replans = [event for event in log.events if event["event"] == "replanned"]
    arrivals = [event for event in log.events if event["event"] == "arrived"]
    if len(changes) != 1 or len(arrivals) != 1:
        raise RuntimeError("Level-4 demo must log one change and one arrival")
    if arrivals[0]["step"] < changes[0]["step"]:
        raise RuntimeError("Level-4 arrival was logged before the change")

    if env.task == "goal_change":
        if changes[0].get("goal") != tuple(int(x) for x in env.goal_pos):
            raise RuntimeError("Level-4 goal-change log does not name the new goal")
        later_paths = [
            event.get("path_list") or []
            for event in replans
            if event["step"] >= changes[0]["step"]
        ]
        new_goal = tuple(int(x) for x in env.goal_pos)
        if not any(path and path[-1] == new_goal for path in later_paths):
            raise RuntimeError("Level-4 replan after goal change does not end at the new goal")
        return

    blocked = tuple(int(x) for x in env.blocked_cell)
    if changes[0].get("cell") != blocked:
        raise RuntimeError("Level-4 block log does not name the blocked cell")
    blocked_edges = [
        event
        for event in log.events
        if event["event"] == "memory_updated"
        and any(
            status == BLOCKED
            and (
                tuple(cell) == blocked
                or _edge_enters_cell(cell, action, blocked)
            )
            for cell, action, status in event.get("edge_list") or []
        )
    ]
    if not blocked_edges:
        raise RuntimeError("Level-4 memory log never recorded the blocked cell")
    later_paths = [
        event.get("path_list") or []
        for event in replans
        if event["step"] >= changes[0]["step"]
    ]
    if not later_paths:
        raise RuntimeError("Level-4 demo never replanned after the block")
    if env.task == "permanent_block" and any(blocked in path for path in later_paths):
        raise RuntimeError("Level-4 replan after the permanent block still enters the blocked cell")
    if env.task == "temporary_block" and blocked in later_paths[0]:
        raise RuntimeError("Level-4 first replan after the temporary block still enters the blocked cell")


def run_level4_connect_episode(env, agent):
    state = np.array(env.current_pos, copy=True)
    steps = 0
    done = False
    first_plan = None
    change_plan = None
    change_occupancy = None
    reopen_seen = False
    reopen_step = None
    position_at_reopen = None
    change_confirmed = False
    log = Level4DemoLog(env.task)
    recovery = {
        "visited_reopened": False,
        "confirmed_free": False,
        "plan_reused": False,
    }

    while not done and steps < LEVEL4_MAX_STEPS:
        action = int(agent.select_action(state))
        if first_plan is None:
            first_plan = read_agent_plan(agent)
            if first_plan is None:
                raise RuntimeError("Level-4 planner produced no path at episode start")
        log.note_replan(steps, agent)

        next_state, reward, done, _, info = env.step(action)
        agent.learn(state, action, reward, next_state, done, steps)

        if info.get("goal_changed") and hasattr(agent, "set_goal_position"):
            agent.set_goal_position(env.goal_pos)

        if not change_confirmed and env._steps >= LEVEL4_EVENT_STEP:
            if env.task == "goal_change" and env.goal_changed:
                change_confirmed = True
            elif env.blocked_cell is not None:
                blocked_known = any(
                    status == BLOCKED
                    and (
                        tuple(cell) == tuple(env.blocked_cell)
                        or _edge_enters_cell(cell, action, env.blocked_cell)
                    )
                    for cell, action, status in read_agent_occupancy(agent)
                )
                if blocked_known:
                    change_confirmed = True
            if change_confirmed:
                change_occupancy = read_agent_occupancy(agent)
                change_plan = read_agent_plan(agent)
                if not change_occupancy:
                    raise RuntimeError("Level-4 occupancy map stayed empty after the change")
                if change_plan is None and not done:
                    raise RuntimeError("Level-4 planner produced no path after the change")

        if env.reopened:
            reopen_seen = True
            if reopen_step is None:
                reopen_step = int(env.reopen_step)
                position_at_reopen = tuple(int(x) for x in env.current_pos)

        state = np.array(next_state, copy=True)
        steps += 1
        record_level4_step(log, env, agent, state)
        note_shortcut_recovery(env, agent, recovery)

    success = bool(np.array_equal(state, env.goal_pos))
    final_occupancy = read_agent_occupancy(agent)
    final_plan = read_agent_plan(agent)
    if not final_occupancy:
        raise RuntimeError("Level-4 occupancy map stayed empty at episode end")

    if not change_confirmed:
        raise RuntimeError("Level-4 demo never confirmed the scheduled change")
    assert_level4_log(log, env)

    if env.task == "temporary_block":
        if LEVEL4_REOPEN_MUST_OCCUR_BEFORE_ARRIVAL and not reopen_seen:
            raise RuntimeError("Level-4 temporary_block must reopen before arrival")
        if reopen_step != LEVEL4_REOPEN_STEP:
            raise RuntimeError("Level-4 temporary_block reopened at the wrong step")
        if success and reopen_step >= steps:
            raise RuntimeError("Level-4 temporary_block arrived before the reopen")
        assert_temporary_shortcut_recovery(env, recovery)

    return {
        "success": int(success),
        "steps": steps,
        "goal_pos": tuple(int(x) for x in env.goal_pos),
        "blocked_cell": env.blocked_cell if env.blocked_cell is not None else "",
        "reopen_seen": int(reopen_seen),
        "reopen_step": reopen_step if reopen_step is not None else "",
        "visited_reopened": int(recovery["visited_reopened"]),
        "plan_reused": int(recovery["plan_reused"]),
        "position_at_reopen": position_at_reopen if position_at_reopen is not None else "",
        "first_plan": first_plan,
        "change_plan": change_plan,
        "final_plan": final_plan,
        "change_occupancy_counts": occupancy_counts(change_occupancy or []),
        "final_occupancy_counts": occupancy_counts(final_occupancy),
        "change_occupancy_edges": len(change_occupancy or []),
        "final_occupancy_edges": len(final_occupancy),
        "log_events": [event["event"] for event in log.events],
    }


def draw_level4_frame(viz, env, agent, steps):
    viz.draw(
        true_maze=env.maze,
        occupancy_edges=read_agent_occupancy(agent),
        plan=read_agent_plan(agent),
        agent_pos=tuple(int(x) for x in env.current_pos),
        goal_pos=tuple(int(x) for x in env.goal_pos),
        blocked_cell=current_blocked_cell(env),
        status_lines=demo_status_lines(env, steps),
    )


def run_level4_visual_episode(env, agent, viz, step_delay_ms=200, frame_callback=None):
    state = np.array(env.current_pos, copy=True)
    steps = 0
    done = False
    first_plan = None
    change_confirmed = False
    reopen_seen = False
    reopen_step = None
    log = Level4DemoLog(env.task)
    recovery = {
        "visited_reopened": False,
        "confirmed_free": False,
        "plan_reused": False,
    }

    while not done and steps < LEVEL4_MAX_STEPS and viz.running:
        if not viz.handle_events():
            break
        if viz.paused:
            draw_level4_frame(viz, env, agent, steps)
            pygame.time.wait(100)
            continue

        action = int(agent.select_action(state))
        if first_plan is None:
            first_plan = read_agent_plan(agent)
            if first_plan is None:
                raise RuntimeError("Level-4 planner produced no path at episode start")
        log.note_replan(steps, agent)

        draw_level4_frame(viz, env, agent, steps)
        if frame_callback is not None:
            frame_callback(env, agent, steps)
        if step_delay_ms:
            pygame.time.wait(step_delay_ms)

        next_state, reward, done, _, info = env.step(action)
        agent.learn(state, action, reward, next_state, done, steps)

        if info.get("goal_changed") and hasattr(agent, "set_goal_position"):
            agent.set_goal_position(env.goal_pos)

        if not change_confirmed and env._steps >= LEVEL4_EVENT_STEP:
            if env.task == "goal_change" and env.goal_changed:
                change_confirmed = True
            elif env.blocked_cell is not None:
                blocked_known = any(
                    status == BLOCKED
                    and (
                        tuple(cell) == tuple(env.blocked_cell)
                        or _edge_enters_cell(cell, action, env.blocked_cell)
                    )
                    for cell, action, status in read_agent_occupancy(agent)
                )
                if blocked_known:
                    change_confirmed = True

        if env.reopened:
            reopen_seen = True
            if reopen_step is None:
                reopen_step = int(env.reopen_step)

        state = np.array(next_state, copy=True)
        steps += 1
        record_level4_step(log, env, agent, state)
        note_shortcut_recovery(env, agent, recovery)

    draw_level4_frame(viz, env, agent, steps)
    if frame_callback is not None:
        frame_callback(env, agent, steps)

    success = bool(np.array_equal(state, env.goal_pos))
    if env.task == "temporary_block":
        if LEVEL4_REOPEN_MUST_OCCUR_BEFORE_ARRIVAL and not reopen_seen:
            raise RuntimeError("Level-4 temporary_block must reopen before arrival")
        if reopen_step != LEVEL4_REOPEN_STEP:
            raise RuntimeError("Level-4 temporary_block reopened at the wrong step")
        if success and reopen_step >= steps:
            raise RuntimeError("Level-4 temporary_block arrived before the reopen")
        if viz.running:
            assert_temporary_shortcut_recovery(env, recovery)
    if not change_confirmed:
        raise RuntimeError("Level-4 demo never confirmed the scheduled change")
    if viz.running:
        assert_level4_log(log, env)

    return {
        "success": int(success),
        "steps": steps,
        "goal_pos": tuple(int(x) for x in env.goal_pos),
        "blocked_cell": env.blocked_cell if env.blocked_cell is not None else "",
        "reopen_seen": int(reopen_seen),
        "reopen_step": reopen_step if reopen_step is not None else "",
        "visited_reopened": int(recovery["visited_reopened"]),
        "plan_reused": int(recovery["plan_reused"]),
        "log_events": [event["event"] for event in log.events],
    }


def run_level4_interactive_episode(env, agent, viz, step_delay_ms=200, frame_callback=None):
    observation = demo_local_observation(env)
    steps = 0
    done = False

    while not done and steps < LEVEL4_MAX_STEPS and viz.running:
        if not handle_interactive_events(viz, env):
            break
        observation = demo_local_observation(env)
        if viz.paused:
            draw_level4_frame(viz, env, agent, steps)
            if frame_callback is not None:
                frame_callback(env, agent, steps)
            pygame.time.wait(100)
            continue

        action = agent.select_action(observation)
        draw_level4_frame(viz, env, agent, steps)
        if frame_callback is not None:
            frame_callback(env, agent, steps)
        position = tuple(int(x) for x in env.current_pos)
        goal = tuple(int(x) for x in env.goal_pos)
        if action is None:
            if position == goal:
                done = True
                break
            pygame.time.wait(100)
            continue

        if step_delay_ms:
            pygame.time.wait(step_delay_ms)
            if not handle_interactive_events(viz, env):
                break
            observation = demo_local_observation(env)

        next_observation, reward, done, _, _ = interactive_env_step(env, action)
        agent.learn(observation, action, reward, next_observation, done, steps)
        observation = next_observation
        steps += 1

    draw_level4_frame(viz, env, agent, steps)
    if frame_callback is not None:
        frame_callback(env, agent, steps)
    success = tuple(int(x) for x in env.current_pos) == tuple(int(x) for x in env.goal_pos)
    return {"success": int(success), "steps": steps}


def run_level4_visual_demo(step_delay_ms=200, hold_at_end=True, frame_callback=None):
    if not LEVEL4_VISUALIZATION:
        raise RuntimeError("Level-4 step 3 must open the demonstration window")
    if not LEVEL4_REOPEN_DEMO_TIMING_FROZEN:
        raise RuntimeError("Level-4 demo reopen timing must be frozen")
    if tuple(LEVEL4_DISPLAYS) != ("true_map", "memory_map", "planned_path"):
        raise RuntimeError("Level-4 demo must draw the frozen display set")

    print("Interactive occupancy demo")
    print("  agent=local_obs_occupancy_plan")
    print(f"  displays={list(LEVEL4_DISPLAYS)}")
    print("  left-click true map: toggle aisle/obstacle")
    print("  space=pause, esc=quit")

    viz = Level4Visualization()
    seed_everything(LEVEL4_CONNECT_SEED)
    env = make_level4_env(LEVEL4_CONNECT_SEED, "permanent_block")
    agent = make_level4_interactive_agent(env)
    try:
        current_seed = episode_seed(LEVEL4_CONNECT_SEED, 0)
        prepare_level4_episode(env, agent, current_seed)
        result = run_level4_interactive_episode(
            env,
            agent,
            viz,
            step_delay_ms=step_delay_ms,
            frame_callback=frame_callback,
        )
        print(f"interactive: success={result['success']} steps={result['steps']}")

        while hold_at_end and viz.running:
            if not handle_interactive_events(viz, env):
                break
            draw_level4_frame(viz, env, agent, result["steps"])
            pygame.time.wait(100)
    finally:
        env.close()
        viz.close()


def run_level4_headless_connect():
    if not LEVEL4_REOPEN_DEMO_TIMING_FROZEN:
        raise RuntimeError("Level-4 demo reopen timing must be frozen")

    print("Level-4 headless connect")
    print(f"  agent={LEVEL4_AGENT}, tasks={list(LEVEL4_TASKS)}")
    print(f"  seed={LEVEL4_CONNECT_SEED}, episodes_per_task={LEVEL4_CONNECT_EPISODES_PER_TASK}")
    print(f"  memory_source={LEVEL4_MEMORY_SOURCE}, plan_source={LEVEL4_PLAN_SOURCE}")
    print(f"  event_step={LEVEL4_EVENT_STEP}, reopen_step={LEVEL4_REOPEN_STEP}")

    seed_everything(LEVEL4_CONNECT_SEED)
    for task in LEVEL4_TASKS:
        env = make_level4_env(LEVEL4_CONNECT_SEED, task)
        agent = make_level4_agent(env, LEVEL4_CONNECT_SEED)
        for episode in range(LEVEL4_CONNECT_EPISODES_PER_TASK):
            current_seed = episode_seed(LEVEL4_CONNECT_SEED, episode)
            prepare_level4_episode(env, agent, current_seed)
            result = run_level4_connect_episode(env, agent)
            print(
                f"{task} episode={episode}: "
                f"success={result['success']} steps={result['steps']} "
                f"goal={result['goal_pos']} blocked={result['blocked_cell']} "
                f"reopen_seen={result['reopen_seen']} reopen_step={result['reopen_step']} "
                f"visited_reopened={result['visited_reopened']} plan_reused={result['plan_reused']} "
                f"position_at_reopen={result['position_at_reopen']}"
            )
            print(f"  first_plan={result['first_plan']}")
            print(f"  change_plan={result['change_plan']}")
            print(
                f"  change_occupancy edges={result['change_occupancy_edges']} "
                f"counts={result['change_occupancy_counts']}"
            )
            print(
                f"  final_occupancy edges={result['final_occupancy_edges']} "
                f"counts={result['final_occupancy_counts']}"
            )
        env.close()


if __name__ == "__main__":
    from map_game import run_map_game

    run_map_game()
