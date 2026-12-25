"""Occupancy-map planner for Level 3.

Copied from the evaluator BFS, then changed to read only the agent's
occupancy map. Unknown and free edges are walkable. Blocked edges are
impassable, including edges marked needs_recheck.
"""


def _cell_key(cell):
    return tuple(int(x) for x in cell)


def plan_on_occupancy(occupancy_map, start, goal, height, width):
    """Plan a path from start to goal on the agent occupancy map.

    The planner must not read the true map or evaluator shortest path.
    """
    height = int(height)
    width = int(width)
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid planning map bounds: {(height, width)}")

    start = _cell_key(start)
    goal = _cell_key(goal)
    if start == goal:
        return {
            "found": True,
            "path": [start],
            "actions": [],
            "next_action": None,
        }

    visited = set()
    queue = [(start, [start], [])]
    visited.add(start)

    while queue:
        current, path, actions = queue.pop(0)

        for neighbor in occupancy_map.planning_neighbors(current, height, width):
            next_pos = neighbor["target"]
            action = int(neighbor["action"])
            if next_pos in visited:
                continue

            next_path = path + [next_pos]
            next_actions = actions + [action]
            if next_pos == goal:
                return {
                    "found": True,
                    "path": next_path,
                    "actions": next_actions,
                    "next_action": next_actions[0],
                }

            visited.add(next_pos)
            queue.append((next_pos, next_path, next_actions))

    return {
        "found": False,
        "path": [],
        "actions": [],
        "next_action": None,
    }


def next_planned_action(plan):
    """Return the next action of an occupancy plan, or None if unusable."""
    if not plan or not plan.get("found"):
        return None
    return plan.get("next_action")


def planned_edge_is_valid(occupancy_map, state, action, height, width):
    """A planned next edge is valid only while occupancy still allows it."""
    if action is None:
        return False
    return occupancy_map.planning_step(state, action, height, width) is not None
