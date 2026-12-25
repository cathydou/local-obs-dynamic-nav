"""Thin adapter between an external navigation system and the module.

The adapter converts external pose and adjacent occupancy into the
frozen local observation. It converts the module action and path into
chassis actions the external system can execute.
"""

from minigrid.core.actions import Actions

from external_nav_interface import (
    normalize_external_request,
    require_external_nav_interface_frozen,
    validate_external_response,
)
from local_occupancy_navigator import LocalOccupancyNavigator
from minigrid_external_system import (
    MINIGRID_BLOCKED_OBJECTS,
    MINIGRID_FREE_OBJECTS,
)

MINIGRID_TO_MODULE_DIRECTION = {
    "north": "up",
    "south": "down",
    "west": "left",
    "east": "right",
}
MODULE_ACTION_TO_MINIGRID_HEADING = {
    0: 3,  # up -> north
    1: 1,  # down -> south
    2: 2,  # left -> west
    3: 0,  # right -> east
}
EXTERNAL_OBSERVATION_FIELDS = ("pose", "heading", "adjacent")
EXTERNAL_ADJACENT_DIRECTIONS = ("east", "south", "west", "north")


def minigrid_pose_to_module(pose):
    x, y = (int(pose[0]), int(pose[1]))
    return (y, x)


def module_cell_to_minigrid(cell):
    row, col = (int(cell[0]), int(cell[1]))
    return (col, row)


def translate_adjacent_object(object_name):
    if object_name == "off_map":
        return "off_map"
    if object_name in MINIGRID_FREE_OBJECTS:
        return "free"
    if object_name in MINIGRID_BLOCKED_OBJECTS:
        return "blocked"
    raise ValueError(f"Unsupported external adjacent object: {object_name}")


def translate_external_observation(external_observation, height, width):
    """Convert MiniGrid pose and adjacent occupancy into a module observation."""
    require_external_nav_interface_frozen()
    if not isinstance(external_observation, dict):
        raise TypeError("External observation must be a dict")
    if set(external_observation) != set(EXTERNAL_OBSERVATION_FIELDS):
        raise ValueError("External observation must contain pose, heading, and adjacent")
    adjacent = external_observation["adjacent"]
    if not isinstance(adjacent, dict) or set(adjacent) != set(EXTERNAL_ADJACENT_DIRECTIONS):
        raise ValueError("External adjacent occupancy must contain east, south, west, and north")

    module_adjacent = {}
    for external_direction, module_direction in MINIGRID_TO_MODULE_DIRECTION.items():
        module_adjacent[module_direction] = translate_adjacent_object(
            adjacent[external_direction]
        )
    observation = {
        "position": minigrid_pose_to_module(external_observation["pose"]),
        "adjacent": module_adjacent,
    }
    request = normalize_external_request(
        {
            "height": height,
            "width": width,
            "observation": observation,
            "goal": observation["position"],
            "last_action": None,
        }
    )
    return request["observation"]


def chassis_actions_for_grid_move(heading, grid_action):
    """Turn toward the planned grid direction, then move forward."""
    heading = int(heading)
    if heading not in (0, 1, 2, 3):
        raise ValueError(f"Invalid MiniGrid heading: {heading}")
    if grid_action is None:
        return ()
    target_heading = MODULE_ACTION_TO_MINIGRID_HEADING[int(grid_action)]
    delta = (target_heading - heading) % 4
    if delta == 0:
        turns = ()
    elif delta == 1:
        turns = (int(Actions.right),)
    elif delta == 2:
        turns = (int(Actions.right), int(Actions.right))
    else:
        turns = (int(Actions.left),)
    return turns + (int(Actions.forward),)


class ExternalNavAdapter:
    """Translate external MiniGrid I/O to the frozen navigator contract."""

    def __init__(self, height, width):
        require_external_nav_interface_frozen()
        self.height = int(height)
        self.width = int(width)
        self.navigator = LocalOccupancyNavigator(self.height, self.width)
        self.goal_xy = None

    def reset_memory(self):
        self.navigator.reset_memory()
        self.goal_xy = None

    def set_goal_xy(self, goal_xy):
        self.goal_xy = (int(goal_xy[0]), int(goal_xy[1]))
        self.navigator.set_goal(minigrid_pose_to_module(self.goal_xy))

    def step(self, external_observation, last_action=None):
        if self.goal_xy is None:
            raise RuntimeError("External adapter goal must be set before step")
        observation = translate_external_observation(
            external_observation, self.height, self.width
        )
        request = normalize_external_request(
            {
                "height": self.height,
                "width": self.width,
                "observation": observation,
                "goal": minigrid_pose_to_module(self.goal_xy),
                "last_action": last_action,
            }
        )
        self.navigator.update(request["observation"], request["last_action"])
        action = self.navigator.next_action()
        path = self.navigator.current_path()
        action, path = validate_external_response(
            action,
            path,
            self.height,
            self.width,
            request["observation"]["position"],
            request["goal"],
        )
        heading = int(external_observation["heading"])
        return {
            "action": action,
            "path": tuple(module_cell_to_minigrid(cell) for cell in path),
            "chassis_actions": chassis_actions_for_grid_move(heading, action),
        }
