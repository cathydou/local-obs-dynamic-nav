"""External MiniGrid system: localization, sensing, and chassis.

The navigator module never talks to MiniGrid directly. This system
publishes pose, heading, and adjacent occupancy, then executes chassis
actions.
"""

from minigrid.core.actions import Actions

from minigrid_blocked_corridor_env import (
    MINIGRID_BLOCK_XY,
    MINIGRID_GOAL_XY,
    MINIGRID_SIM_SIZE,
    MINIGRID_START_XY,
    BlockedCorridorEnv,
)

MINIGRID_NEIGHBOR_DELTA = {
    "east": (1, 0),
    "south": (0, 1),
    "west": (-1, 0),
    "north": (0, -1),
}
MINIGRID_FREE_OBJECTS = ("empty", "goal", "floor")
MINIGRID_BLOCKED_OBJECTS = ("wall", "ball", "box", "lava", "key", "door")
MINIGRID_CHASSIS_ACTIONS = (
    int(Actions.left),
    int(Actions.right),
    int(Actions.forward),
)


class MiniGridExternalSystem:
    """Stand-in for an external navigation stack backed by MiniGrid."""

    def __init__(self, max_steps=200, render_mode=None):
        self.env = BlockedCorridorEnv(max_steps=max_steps, render_mode=render_mode)
        self.last_obs = None
        self.terminated = False
        self.truncated = False

    @property
    def height(self):
        return int(self.env.height)

    @property
    def width(self):
        return int(self.env.width)

    def reset(self, seed=0):
        if self.height != MINIGRID_SIM_SIZE or self.width != MINIGRID_SIM_SIZE:
            raise RuntimeError("External MiniGrid bounds changed")
        self.last_obs, _info = self.env.reset(seed=seed)
        self.terminated = False
        self.truncated = False
        return self.sense()

    def pose_xy(self):
        x, y = self.env.agent_pos
        return (int(x), int(y))

    def heading(self):
        return int(self.env.agent_dir)

    def goal_xy(self):
        return MINIGRID_GOAL_XY

    def start_xy(self):
        return MINIGRID_START_XY

    def sense(self):
        """Return localization and adjacent occupancy. Do not include the true map."""
        pose = self.pose_xy()
        adjacent = {}
        for name, (delta_x, delta_y) in MINIGRID_NEIGHBOR_DELTA.items():
            adjacent[name] = self._adjacent_object(pose[0] + delta_x, pose[1] + delta_y)
        return {
            "pose": pose,
            "heading": self.heading(),
            "adjacent": adjacent,
        }

    def execute_chassis_actions(self, chassis_actions, after_action=None):
        if self.terminated or self.truncated:
            raise RuntimeError("External chassis cannot move after the episode ended")
        for action in chassis_actions:
            action = int(action)
            if action not in MINIGRID_CHASSIS_ACTIONS:
                raise ValueError(f"Unsupported MiniGrid chassis action: {action}")
            self.last_obs, _reward, terminated, truncated, _info = self.env.step(action)
            self.terminated = bool(terminated)
            self.truncated = bool(truncated)
            if after_action is not None:
                after_action()
            if self.terminated or self.truncated:
                break
        return self.sense()

    def capture_frame(self):
        """Return a full-map RGB frame for video display."""
        return self.env.get_frame(highlight=False, tile_size=48, agent_pov=False)

    def block_corridor(self, cell=None):
        if cell is None:
            cell = MINIGRID_BLOCK_XY
        self.env.block_corridor(cell)
        if self.env.grid.get(*cell) is None:
            raise RuntimeError("External corridor block did not close the cell")
        return self.sense()

    def corridor_blocked(self):
        return bool(self.env.corridor_blocked)

    def block_xy(self):
        return self.env.block_xy

    def snapshot_prior_map(self):
        """Return the stored occupancy map at the current time.

        The original external navigator may use this stored map. The
        local-update module must not receive it.
        """
        prior_map = []
        for y in range(self.height):
            row = []
            for x in range(self.width):
                cell = self.env.grid.get(x, y)
                if cell is None or cell.type in MINIGRID_FREE_OBJECTS:
                    row.append(0)
                else:
                    row.append(1)
            prior_map.append(row)
        return tuple(tuple(row) for row in prior_map)

    def reached_goal(self):
        return self.pose_xy() == self.goal_xy()

    def close(self):
        self.env.close()

    def _adjacent_object(self, x, y):
        if not (0 <= x < self.width and 0 <= y < self.height):
            return "off_map"
        cell = self.env.grid.get(x, y)
        if cell is None:
            return "empty"
        object_name = cell.type
        if object_name in MINIGRID_FREE_OBJECTS or object_name in MINIGRID_BLOCKED_OBJECTS:
            return object_name
        raise ValueError(f"Unsupported MiniGrid adjacent object: {object_name}")
