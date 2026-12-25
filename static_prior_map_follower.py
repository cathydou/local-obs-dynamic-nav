"""Original external navigation: follow a path planned on the stored map.

Copied from the evaluator BFS, then changed to run on the MiniGrid
prior map. The stored map is not updated after the corridor changes.
When the next planned cell is blocked, this navigator stops and waits
for a manual map update.
"""

from external_nav_adapter import chassis_actions_for_grid_move
from minigrid_external_system import MINIGRID_BLOCKED_OBJECTS

MINIGRID_STEP_ACTION = {
    (0, -1): 0,  # north -> up
    (0, 1): 1,   # south -> down
    (-1, 0): 2,  # west -> left
    (1, 0): 3,   # east -> right
}
PRIOR_MAP_DELTAS = (
    (0, -1),
    (0, 1),
    (-1, 0),
    (1, 0),
)


def plan_on_prior_map(prior_map, start, goal):
    """Breadth-first search on the stored MiniGrid occupancy map."""
    height = len(prior_map)
    width = len(prior_map[0])
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    if start == goal:
        return True, [start]

    visited = set()
    queue = [(start, [start])]
    visited.add(start)

    while queue:
        current, path = queue.pop(0)
        for delta_x, delta_y in PRIOR_MAP_DELTAS:
            next_pos = (current[0] + delta_x, current[1] + delta_y)
            if not (0 <= next_pos[0] < width and 0 <= next_pos[1] < height):
                continue
            if prior_map[next_pos[1]][next_pos[0]] == 1:
                continue
            if next_pos in visited:
                continue
            next_path = path + [next_pos]
            if next_pos == goal:
                return True, next_path
            visited.add(next_pos)
            queue.append((next_pos, next_path))

    return False, []


def grid_action_between(start, goal):
    delta = (int(goal[0]) - int(start[0]), int(goal[1]) - int(start[1]))
    if delta not in MINIGRID_STEP_ACTION:
        raise ValueError(f"Prior-map path step is not adjacent: {start} -> {goal}")
    return MINIGRID_STEP_ACTION[delta]


def next_cell_is_blocked(observation, next_cell):
    pose = observation["pose"]
    adjacent = observation["adjacent"]
    neighbors = {
        (pose[0] + 1, pose[1]): adjacent["east"],
        (pose[0], pose[1] + 1): adjacent["south"],
        (pose[0] - 1, pose[1]): adjacent["west"],
        (pose[0], pose[1] - 1): adjacent["north"],
    }
    object_name = neighbors.get(tuple(next_cell))
    if object_name is None:
        return False
    return object_name in MINIGRID_BLOCKED_OBJECTS or object_name == "off_map"


class StaticPriorMapFollower:
    """Follow one stored-map path and stop when that map becomes stale."""

    def __init__(self, prior_map, start, goal):
        self.prior_map = prior_map
        self.goal = (int(goal[0]), int(goal[1]))
        found, path = plan_on_prior_map(prior_map, start, goal)
        if not found:
            raise RuntimeError("Original stored map has no path from start to goal")
        self.path = tuple((int(cell[0]), int(cell[1])) for cell in path)
        self.manual_map_update_needed = 0
        self.stopped_on_stale_map = False

    def step(self, observation):
        pose = (int(observation["pose"][0]), int(observation["pose"][1]))
        heading = int(observation["heading"])
        if pose == self.goal:
            return {
                "action": None,
                "path": (self.goal,),
                "chassis_actions": (),
            }
        if pose not in self.path:
            self._stop_for_manual_update()
            return self._stop_command()

        index = self.path.index(pose)
        remaining = self.path[index:]
        if len(remaining) < 2:
            self._stop_for_manual_update()
            return self._stop_command()

        next_cell = remaining[1]
        if next_cell_is_blocked(observation, next_cell):
            self._stop_for_manual_update()
            return self._stop_command()

        action = grid_action_between(pose, next_cell)
        return {
            "action": action,
            "path": remaining,
            "chassis_actions": chassis_actions_for_grid_move(heading, action),
        }

    def note_failed_move(self):
        self._stop_for_manual_update()

    def _stop_for_manual_update(self):
        self.stopped_on_stale_map = True
        self.manual_map_update_needed = 1

    def _stop_command(self):
        return {
            "action": None,
            "path": (),
            "chassis_actions": (),
        }
