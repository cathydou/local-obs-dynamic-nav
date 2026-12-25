"""Frozen public interface for the local occupancy navigator.

Any caller that can provide map bounds, a local observation, and a
goal may use this module. The caller may be the Level-5 environment,
a larger map, or an external navigation stack.

The module receives local observation and a goal. It keeps occupancy
memory internally. It returns the next action or the current path.

The public navigator implements this interface. Level-5 official
results stay on the existing Level-5 entry.
"""

from occupancy_map import (
    ACTION_DELTA,
    BLOCKED,
    DIRECTION_ACTION,
    FREE,
    UNKNOWN,
    VISIBLE_CELL_STATES,
)

NAVIGATOR_INTERFACE_FROZEN = True

NAVIGATOR_MAP_BOUNDS = "height_and_width"
# Map size is a caller parameter. It is not a Level-5 constant.

NAVIGATOR_OBSERVATION_FIELDS = ("position", "adjacent")
NAVIGATOR_VISIBLE_DIRECTIONS = tuple(DIRECTION_ACTION)
NAVIGATOR_VISIBLE_CELL_STATES = VISIBLE_CELL_STATES
NAVIGATOR_OBSERVATION_RANGE = 1
# Each step the caller gives the current cell and the four adjacent
# cells. Each adjacent cell is free, blocked, or off_map. The
# observation must not include a true map.

NAVIGATOR_ACTIONS = {
    action: direction for direction, action in DIRECTION_ACTION.items()
}
NAVIGATOR_ACTION_DELTA = ACTION_DELTA
NAVIGATOR_GOAL_REQUIRED = True
# The goal cell may be given. A warehouse pickup point is usually known.

NAVIGATOR_FORBIDDEN_INPUTS = (
    "true_map",
    "maze",
    "shortest_path",
    "change_type",
    "task",
    "reward",
    "done",
    "info",
)
# Callers must not pass a true map, shortest path, change type, task
# name, or Gym reward into the module.

NAVIGATOR_PUBLIC_METHODS = (
    "reset_memory",
    "set_goal",
    "update",
    "next_action",
    "current_path",
)
NAVIGATOR_NO_PATH_ACTION = None
NAVIGATOR_NO_PATH = ()
NAVIGATOR_AT_GOAL_ACTION = None
NAVIGATOR_RECHECK_WHEN_NO_PATH = True
# If occupancy planning finds no path to the goal, the navigator may
# return a path to a viewpoint of a previously blocked cell and
# reobserve it. It returns no action only after those rechecks still
# leave no path.

NAVIGATOR_OCCUPANCY_STATES = (UNKNOWN, FREE, BLOCKED)
NAVIGATOR_PRIMARY_UPDATE = "local_observation"
NAVIGATOR_COLLISION_ROLE = "fallback_confirmation"
# A visible blocked cell must update occupancy before the caller
# enters it. Collision remains fallback confirmation when the last
# action did not change position.

NAVIGATOR_PLANNER_INPUT = "occupancy_memory_only"
NAVIGATOR_UNKNOWN_EDGE_POLICY = "walkable"
NAVIGATOR_BLOCKED_EDGE_POLICY = "impassable"
NAVIGATOR_REPLAN_TRIGGERS = (
    "episode_start",
    "goal_change",
    "occupancy_conflict",
    "reopen_confirmed",
    "planned_edge_invalid",
    "visible_occupancy_change",
)
# Replan from the current cell to the current goal after any trigger.
# These rules belong to the module. A caller may request the same
# triggers, but the module must not import Level-5 constants.

NAVIGATOR_CALLER_LOOP = (
    "read_local_observation",
    "update",
    "next_action",
    "execute_action_or_report_no_path",
)
# Level-5 is one caller. Any other system that can supply this
# observation and goal is also a valid caller.


def require_navigator_interface_frozen():
    if not NAVIGATOR_INTERFACE_FROZEN:
        raise RuntimeError("Navigator interface must be frozen before use")
    if NAVIGATOR_MAP_BOUNDS != "height_and_width":
        raise ValueError("Navigator map bounds must be height and width")
    if NAVIGATOR_OBSERVATION_FIELDS != ("position", "adjacent"):
        raise ValueError("Navigator observation must contain only position and adjacent")
    if NAVIGATOR_VISIBLE_DIRECTIONS != ("up", "down", "left", "right"):
        raise ValueError("Navigator observation must use the four adjacent directions")
    if NAVIGATOR_VISIBLE_CELL_STATES != ("free", "blocked", "off_map"):
        raise ValueError("Navigator visible cell states must be free, blocked, or off_map")
    if NAVIGATOR_PUBLIC_METHODS != (
        "reset_memory",
        "set_goal",
        "update",
        "next_action",
        "current_path",
    ):
        raise ValueError("Navigator public methods do not match the frozen interface")
    if NAVIGATOR_GOAL_REQUIRED is not True:
        raise ValueError("Navigator callers must provide a goal")
    if NAVIGATOR_REPLAN_TRIGGERS != (
        "episode_start",
        "goal_change",
        "occupancy_conflict",
        "reopen_confirmed",
        "planned_edge_invalid",
        "visible_occupancy_change",
    ):
        raise ValueError("Navigator replan triggers do not match the frozen interface")


def normalize_map_bounds(height, width):
    require_navigator_interface_frozen()
    height = int(height)
    width = int(width)
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid navigator map bounds: {(height, width)}")
    return height, width


def _as_cell(cell):
    if cell is None:
        raise ValueError("Navigator cell is missing")
    values = tuple(int(x) for x in cell)
    if len(values) != 2:
        raise ValueError(f"Navigator cell must have two coordinates: {cell}")
    return values


def normalize_cell(cell, height, width):
    height, width = normalize_map_bounds(height, width)
    row, col = _as_cell(cell)
    if not (0 <= row < height and 0 <= col < width):
        raise ValueError(f"Navigator cell is outside map bounds: {(row, col)}")
    return (row, col)


def normalize_goal(goal, height, width):
    if not NAVIGATOR_GOAL_REQUIRED:
        raise RuntimeError("Navigator goal requirement is not frozen")
    return normalize_cell(goal, height, width)


def normalize_action(action, allow_none=False):
    require_navigator_interface_frozen()
    if action is None:
        if allow_none:
            return None
        raise ValueError("Navigator action is missing")
    action = int(action)
    if action not in NAVIGATOR_ACTIONS:
        raise ValueError(f"Invalid navigator action: {action}")
    return action


def _reject_forbidden_fields(payload, label):
    extra = [name for name in NAVIGATOR_FORBIDDEN_INPUTS if name in payload]
    if extra:
        raise ValueError(f"{label} must not include {extra}")


def normalize_observation(observation, height, width):
    """Return a frozen local observation: position plus four adjacent cells."""
    require_navigator_interface_frozen()
    height, width = normalize_map_bounds(height, width)
    if not isinstance(observation, dict):
        raise TypeError("Navigator observation must be a local observation dict")
    _reject_forbidden_fields(observation, "Navigator observation")
    if set(observation) != set(NAVIGATOR_OBSERVATION_FIELDS):
        raise ValueError("Navigator observation must contain only position and adjacent")

    adjacent = observation["adjacent"]
    if not isinstance(adjacent, dict):
        raise TypeError("Navigator adjacent observation must be a dict")
    _reject_forbidden_fields(adjacent, "Navigator adjacent observation")
    if set(adjacent) != set(NAVIGATOR_VISIBLE_DIRECTIONS):
        raise ValueError("Navigator observation must contain the four adjacent directions")

    position = normalize_cell(observation["position"], height, width)
    normalized_adjacent = {}
    for direction in NAVIGATOR_VISIBLE_DIRECTIONS:
        cell_state = adjacent[direction]
        if cell_state not in NAVIGATOR_VISIBLE_CELL_STATES:
            raise ValueError(f"Unsupported visible cell state: {cell_state}")
        delta_row, delta_col = ACTION_DELTA[DIRECTION_ACTION[direction]]
        target = (position[0] + delta_row, position[1] + delta_col)
        on_map = 0 <= target[0] < height and 0 <= target[1] < width
        if cell_state == "off_map" and on_map:
            raise ValueError(f"Visible {direction} cell is on the map and cannot be off_map")
        if cell_state != "off_map" and not on_map:
            raise ValueError(f"Visible {direction} cell is off the map and must be off_map")
        normalized_adjacent[direction] = cell_state

    return {
        "position": position,
        "adjacent": normalized_adjacent,
    }


def normalize_path(path, height, width):
    require_navigator_interface_frozen()
    if path is None:
        raise ValueError("Navigator path is missing")
    cells = tuple(normalize_cell(cell, height, width) for cell in path)
    return cells


def validate_public_outputs(action, path, height, width, position, goal):
    """Check that action and path match the frozen output contract."""
    require_navigator_interface_frozen()
    position = normalize_cell(position, height, width)
    goal = normalize_goal(goal, height, width)
    path = normalize_path(path, height, width)
    action = normalize_action(action, allow_none=True)

    if position == goal:
        if action is not NAVIGATOR_AT_GOAL_ACTION:
            raise ValueError("Navigator must return no action after reaching the goal")
        if path != (goal,):
            raise ValueError("Navigator path at the goal must contain only the goal cell")
        return action, path

    if not path:
        if action is not NAVIGATOR_NO_PATH_ACTION:
            raise ValueError("Navigator must return no action when no path exists")
        return action, path

    if path[0] != position:
        raise ValueError("Navigator path must start at the current cell")
    if path[-1] != goal and not NAVIGATOR_RECHECK_WHEN_NO_PATH:
        raise ValueError("Navigator path must end at the current goal")
    if action is None:
        raise ValueError("Navigator must return the next action while a path exists")

    delta_row, delta_col = ACTION_DELTA[action]
    expected = (position[0] + delta_row, position[1] + delta_col)
    if len(path) < 2 or path[1] != expected:
        raise ValueError("Navigator next action must follow the current path")
    return action, path
