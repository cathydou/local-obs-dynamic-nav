"""Frozen integration point for an external navigation system.

The integration point is the local occupancy map. It is not task
scheduling, and it is not a ROS node graph.

The external system owns localization, sensing, and the chassis.
This module owns occupancy memory, stale-map updates, and replanning.
It returns the next action or the current path.

A later adapter may translate ROS, Nav2, or another stack into this
contract. The module itself must not import those stacks.
"""

from navigator_interface import (
    NAVIGATOR_AT_GOAL_ACTION,
    NAVIGATOR_CALLER_LOOP,
    NAVIGATOR_FORBIDDEN_INPUTS,
    NAVIGATOR_GOAL_REQUIRED,
    NAVIGATOR_MAP_BOUNDS,
    NAVIGATOR_NO_PATH,
    NAVIGATOR_NO_PATH_ACTION,
    NAVIGATOR_OBSERVATION_FIELDS,
    NAVIGATOR_PUBLIC_METHODS,
    NAVIGATOR_VISIBLE_CELL_STATES,
    NAVIGATOR_VISIBLE_DIRECTIONS,
    normalize_action,
    normalize_goal,
    normalize_map_bounds,
    normalize_observation,
    require_navigator_interface_frozen,
    validate_public_outputs,
)

EXTERNAL_NAV_INTERFACE_FROZEN = True

EXTERNAL_INTEGRATION_POINT = "local_occupancy_map"
EXTERNAL_NOT_INTEGRATION_POINTS = (
    "task_scheduling",
    "ros_node_graph",
    "nav2_plugin_internals",
)
# Connect at the local map. Do not start by learning the whole ROS
# stack, and do not put this module in charge of warehouse jobs.

EXTERNAL_SYSTEM_OWNS = (
    "localization",
    "sensing",
    "chassis",
)
MODULE_OWNS = (
    "occupancy_memory",
    "stale_map_update",
    "replanning",
)
# The external system says where the robot is, what is next to it,
# and then executes the returned action or path. The module updates
# occupancy and, after the map becomes stale, returns a new path.

EXTERNAL_TO_MODULE_FIELDS = (
    "height",
    "width",
    "observation",
    "goal",
    "last_action",
)
MODULE_TO_EXTERNAL_FIELDS = (
    "action",
    "path",
)
EXTERNAL_OBSERVATION_FIELDS = NAVIGATOR_OBSERVATION_FIELDS
EXTERNAL_VISIBLE_DIRECTIONS = NAVIGATOR_VISIBLE_DIRECTIONS
EXTERNAL_VISIBLE_CELL_STATES = NAVIGATOR_VISIBLE_CELL_STATES
EXTERNAL_MAP_BOUNDS = NAVIGATOR_MAP_BOUNDS
EXTERNAL_GOAL_REQUIRED = NAVIGATOR_GOAL_REQUIRED
EXTERNAL_FORBIDDEN_INPUTS = NAVIGATOR_FORBIDDEN_INPUTS + (
    "cmd_vel",
    "laser_scan",
    "tf",
    "costmap",
    "job_queue",
)
# The adapter may read those external messages. The module must not.
# The adapter converts them into the frozen local observation.

EXTERNAL_MODULE_METHODS = NAVIGATOR_PUBLIC_METHODS
EXTERNAL_CALLER_LOOP = NAVIGATOR_CALLER_LOOP
EXTERNAL_NO_PATH_ACTION = NAVIGATOR_NO_PATH_ACTION
EXTERNAL_NO_PATH = NAVIGATOR_NO_PATH
EXTERNAL_AT_GOAL_ACTION = NAVIGATOR_AT_GOAL_ACTION

EXTERNAL_ADAPTER_ROLE = "translate_observation_and_command"
EXTERNAL_ADAPTER_IMPLEMENTED = True
# The adapter translates external observation and command. It does not
# take over localization, sensing, chassis control, or task scheduling.

EXTERNAL_ROS_REQUIRED = False
EXTERNAL_LEVEL5_ENV_REQUIRED = False
EXTERNAL_SIM_STACK = "minigrid"
# A valid caller only needs map bounds, a local observation, a goal,
# and a way to execute the returned action or path. Step 9 uses
# MiniGrid as the external simulation. ROS is still not required.


def require_external_nav_interface_frozen():
    require_navigator_interface_frozen()
    if not EXTERNAL_NAV_INTERFACE_FROZEN:
        raise RuntimeError("External navigation interface must be frozen before use")
    if EXTERNAL_INTEGRATION_POINT != "local_occupancy_map":
        raise ValueError("External integration point must be the local occupancy map")
    if EXTERNAL_NOT_INTEGRATION_POINTS != (
        "task_scheduling",
        "ros_node_graph",
        "nav2_plugin_internals",
    ):
        raise ValueError("External integration must not start from task scheduling or ROS internals")
    if EXTERNAL_SYSTEM_OWNS != ("localization", "sensing", "chassis"):
        raise ValueError("External system must own localization, sensing, and chassis")
    if MODULE_OWNS != ("occupancy_memory", "stale_map_update", "replanning"):
        raise ValueError("Navigator module must own occupancy memory, stale-map update, and replanning")
    if EXTERNAL_TO_MODULE_FIELDS != (
        "height",
        "width",
        "observation",
        "goal",
        "last_action",
    ):
        raise ValueError("External inputs to the module do not match the frozen contract")
    if MODULE_TO_EXTERNAL_FIELDS != ("action", "path"):
        raise ValueError("Module outputs do not match the frozen contract")
    if EXTERNAL_ADAPTER_ROLE != "translate_observation_and_command":
        raise ValueError("External adapter must only translate observation and command")
    if EXTERNAL_ROS_REQUIRED:
        raise RuntimeError("External integration must not require ROS")
    if EXTERNAL_LEVEL5_ENV_REQUIRED:
        raise RuntimeError("External integration must not depend on the Level-5 environment")
    if not EXTERNAL_ADAPTER_IMPLEMENTED:
        raise RuntimeError("External adapter must translate observation and command")
    if EXTERNAL_SIM_STACK != "minigrid":
        raise ValueError("Step-9 external simulation must be MiniGrid")


def _reject_external_forbidden_fields(payload, label):
    extra = [name for name in EXTERNAL_FORBIDDEN_INPUTS if name in payload]
    if extra:
        raise ValueError(f"{label} must not include {extra}")


def normalize_external_request(request):
    """Validate one external caller request against the frozen contract."""
    require_external_nav_interface_frozen()
    if not isinstance(request, dict):
        raise TypeError("External navigation request must be a dict")
    _reject_external_forbidden_fields(request, "External navigation request")
    if set(request) != set(EXTERNAL_TO_MODULE_FIELDS):
        raise ValueError(
            "External navigation request must contain only height, width, "
            "observation, goal, and last_action"
        )

    height, width = normalize_map_bounds(request["height"], request["width"])
    observation = normalize_observation(request["observation"], height, width)
    goal = normalize_goal(request["goal"], height, width)
    last_action = normalize_action(request["last_action"], allow_none=True)
    return {
        "height": height,
        "width": width,
        "observation": observation,
        "goal": goal,
        "last_action": last_action,
    }


def validate_external_response(action, path, height, width, position, goal):
    """Check that the module response can be executed by an external caller."""
    require_external_nav_interface_frozen()
    return validate_public_outputs(action, path, height, width, position, goal)
