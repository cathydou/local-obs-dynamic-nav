"""Local occupancy navigator with the frozen public interface.

Callers provide map bounds, a local observation, and a goal. The
navigator keeps occupancy memory and returns the next action or path.
"""

from navigator_interface import (
    NAVIGATOR_ACTIONS,
    NAVIGATOR_REPLAN_TRIGGERS,
    normalize_action,
    normalize_goal,
    normalize_map_bounds,
    normalize_observation,
    require_navigator_interface_frozen,
    validate_public_outputs,
)
from occupancy_map import ACTION_DELTA, BLOCKED, DIRECTION_ACTION, OccupancyMap
from occupancy_planner import next_planned_action, plan_on_occupancy, planned_edge_is_valid

NAVIGATOR_ACTION_COUNT = len(NAVIGATOR_ACTIONS)


class LocalOccupancyNavigator:
    """Public navigator: local observation and goal in, action or path out."""

    def __init__(self, height, width):
        require_navigator_interface_frozen()
        self.planning_height, self.planning_width = normalize_map_bounds(height, width)
        self.goal_pos = None
        self.steps_count = 0
        self.last_occupancy_update = {"conflict": False, "updated": []}
        self.current_plan = None
        self.replan_count = 0
        self.last_replan_step = None
        self.last_replan_triggers = ()
        self.pending_replan_triggers = set()
        self.last_state = None
        self.last_observation = None
        self.recheck_plan = None
        self.recheck_target = None
        self.rechecked_blocked_cells = set()
        self.occupancy_map = OccupancyMap(
            NAVIGATOR_ACTION_COUNT, self.planning_height, self.planning_width
        )

    def reset_memory(self):
        """Clear occupancy memory for a new map or a new task."""
        self.occupancy_map.reset()
        self.steps_count = 0
        self.last_occupancy_update = {"conflict": False, "updated": []}
        self.current_plan = None
        self.replan_count = 0
        self.last_replan_step = None
        self.last_replan_triggers = ()
        self.pending_replan_triggers = set()
        self.last_state = None
        self.last_observation = None
        self.recheck_plan = None
        self.recheck_target = None
        self.rechecked_blocked_cells = set()
        self._request_replan("episode_start")

    def set_goal(self, goal):
        """Change the goal and keep occupancy already seen or remembered."""
        new_goal = normalize_goal(goal, self.planning_height, self.planning_width)
        goal_changed = self.goal_pos is not None and self.goal_pos != new_goal
        remembered = list(self.occupancy_map.known_edges())
        self.goal_pos = new_goal
        if not goal_changed:
            return
        self._request_replan("goal_change")
        if self.last_state is not None:
            self._replan_if_needed(self.last_state)
        current = {
            (tuple(cell), int(action)): status
            for cell, action, status in self.occupancy_map.known_edges()
        }
        for cell, action, status in remembered:
            if current.get((tuple(cell), int(action))) != status:
                raise RuntimeError("Goal change must keep occupancy memory")
        if (
            self.current_plan
            and self.current_plan.get("found")
            and self.current_plan.get("path")
            and tuple(self.current_plan["path"][-1]) != new_goal
        ):
            raise RuntimeError("Goal change must replan to the new goal")

    def update(self, observation, last_action=None):
        """Update occupancy from the last move and the current local observation."""
        if self.goal_pos is None:
            raise RuntimeError("Navigator goal must be set before update")
        observation = normalize_observation(
            observation, self.planning_height, self.planning_width
        )
        last_action = normalize_action(last_action, allow_none=True)
        position = observation["position"]
        adjacent = observation["adjacent"]

        occupancy_update = {"conflict": False, "updated": []}
        previous_state = self.last_state
        if last_action is not None:
            if previous_state is None:
                raise RuntimeError("Navigator cannot apply an action before the first observation")
            expected = self._action_target(previous_state, last_action)
            moved = position != previous_state
            if moved and position != expected:
                raise RuntimeError(
                    f"Navigator move result {position} does not match action {last_action}"
                )
            self.steps_count += 1
            occupancy_update = self.occupancy_map.observe_transition(
                previous_state, last_action, position, self.steps_count
            )
            if not moved:
                self.occupancy_map.lock_blocked(
                    previous_state, last_action, self.steps_count
                )

        visible_update = self.occupancy_map.observe_adjacent(
            position, adjacent, self.steps_count
        )
        occupancy_update = self._merge_occupancy_updates(
            occupancy_update, visible_update
        )
        self.last_occupancy_update = occupancy_update
        self.last_state = position
        self.last_observation = observation

        if last_action is not None:
            self._collect_replan_triggers_after_move(
                previous_state, last_action, position, occupancy_update
            )
        self._replan_after_visible_change(position, adjacent, visible_update)
        self._replan_if_needed(position)
        if occupancy_update.get("conflict"):
            self.rechecked_blocked_cells.clear()
        self._prepare_recheck_if_needed(position)

    def next_action(self):
        """Return the next planned action, or None when at the goal or no path exists."""
        action, _path = self._public_outputs()
        return action

    def current_path(self):
        """Return the current planned path, or an empty tuple when no path exists."""
        _action, path = self._public_outputs()
        return path

    def _public_outputs(self):
        if self.last_observation is None or self.goal_pos is None:
            raise RuntimeError("Navigator must update from a local observation first")
        position = self.last_state
        goal = self.goal_pos
        if position == goal:
            path = (goal,)
            action = None
        else:
            plan = self.current_plan or {}
            if plan.get("found") and plan.get("path"):
                path = tuple(tuple(int(x) for x in cell) for cell in plan["path"])
                action = next_planned_action(plan)
            elif self.recheck_plan and self.recheck_plan.get("found") and self.recheck_plan.get("path"):
                path = tuple(tuple(int(x) for x in cell) for cell in self.recheck_plan["path"])
                action = next_planned_action(self.recheck_plan)
            else:
                path = ()
                action = None
        return validate_public_outputs(
            action,
            path,
            self.planning_height,
            self.planning_width,
            position,
            goal,
        )

    def _merge_occupancy_updates(self, first, second):
        return {
            "conflict": bool(first.get("conflict") or second.get("conflict")),
            "updated": list(first.get("updated") or []) + list(second.get("updated") or []),
        }

    def _plan_enters_visible_block(self, state, adjacent):
        if not self.current_plan or not self.current_plan.get("found"):
            return False
        path = self.current_plan.get("path") or []
        start = tuple(int(x) for x in state)
        if not path or path[0] != start:
            return False
        visible_blocked = set()
        for direction, cell_state in adjacent.items():
            if cell_state != "blocked":
                continue
            visible_blocked.add(self._action_target(start, DIRECTION_ACTION[direction]))
        return any(cell in visible_blocked for cell in path[1:])

    def _replan_after_visible_change(self, state, adjacent, visible_update):
        if self.goal_pos is None:
            return
        plan_blocked = (
            self._planned_next_edge_invalid(state)
            or self._plan_enters_visible_block(state, adjacent)
        )
        if visible_update.get("updated") and (
            visible_update.get("conflict") or plan_blocked
        ):
            self._request_replan("visible_occupancy_change")
        if plan_blocked:
            self._request_replan("planned_edge_invalid")
        if self.pending_replan_triggers:
            self._replan_to_goal(state)

    def _action_target(self, state, action):
        delta_row, delta_col = ACTION_DELTA[int(action)]
        return (int(state[0]) + delta_row, int(state[1]) + delta_col)

    def _planning_goal(self):
        return tuple(int(x) for x in self.goal_pos)

    def _request_replan(self, trigger):
        if trigger not in NAVIGATOR_REPLAN_TRIGGERS:
            raise ValueError(f"Unknown navigator replan trigger: {trigger}")
        self.pending_replan_triggers.add(trigger)

    def _plan_is_usable(self, state):
        if self.pending_replan_triggers:
            return False
        if not self.current_plan or not self.current_plan.get("found"):
            return False
        start = tuple(int(x) for x in state)
        path = self.current_plan.get("path") or []
        if not path or path[0] != start:
            return False
        if self.current_plan.get("goal") != self._planning_goal():
            return False
        next_action = self.current_plan.get("next_action")
        if next_action is None:
            return start == self._planning_goal()
        return planned_edge_is_valid(
            self.occupancy_map,
            start,
            next_action,
            self.planning_height,
            self.planning_width,
        )

    def _planned_next_edge_invalid(self, state):
        if not self.current_plan or not self.current_plan.get("found"):
            return False
        start = tuple(int(x) for x in state)
        path = self.current_plan.get("path") or []
        if not path or path[0] != start:
            return False
        next_action = self.current_plan.get("next_action")
        if next_action is None:
            return False
        return not planned_edge_is_valid(
            self.occupancy_map,
            start,
            next_action,
            self.planning_height,
            self.planning_width,
        )

    def _advance_plan_after_move(self, state, action, next_state):
        if self.pending_replan_triggers:
            return
        if not self.current_plan or not self.current_plan.get("found"):
            return
        start = tuple(int(x) for x in state)
        arrived = tuple(int(x) for x in next_state)
        path = self.current_plan.get("path") or []
        actions = self.current_plan.get("actions") or []
        if start == arrived or not path or path[0] != start:
            return
        if not actions or int(action) != int(actions[0]) or arrived != path[1]:
            self.current_plan = None
            return
        remaining_path = path[1:]
        remaining_actions = actions[1:]
        self.current_plan = {
            "found": True,
            "path": remaining_path,
            "actions": remaining_actions,
            "next_action": remaining_actions[0] if remaining_actions else None,
            "goal": self.current_plan.get("goal"),
        }

    def _collect_replan_triggers_after_move(
        self, state, action, next_state, occupancy_update
    ):
        moved = tuple(int(x) for x in state) != tuple(int(x) for x in next_state)
        if occupancy_update.get("conflict"):
            self._request_replan("occupancy_conflict")
            if moved:
                self._request_replan("reopen_confirmed")

        if not self.pending_replan_triggers:
            self._advance_plan_after_move(state, action, next_state)

        if self._planned_next_edge_invalid(next_state):
            self._request_replan("planned_edge_invalid")

    def _replan_to_goal(self, state):
        plan = plan_on_occupancy(
            self.occupancy_map,
            state,
            self.goal_pos,
            self.planning_height,
            self.planning_width,
        )
        plan["goal"] = self._planning_goal()
        self.current_plan = plan
        self.replan_count += 1
        self.last_replan_step = self.steps_count
        self.last_replan_triggers = tuple(
            trigger
            for trigger in NAVIGATOR_REPLAN_TRIGGERS
            if trigger in self.pending_replan_triggers
        )
        self.pending_replan_triggers = set()
        return plan

    def _replan_if_needed(self, state):
        if self.goal_pos is None:
            return
        if self._plan_is_usable(state):
            return
        if self._planned_next_edge_invalid(state):
            self._request_replan("planned_edge_invalid")
        self._replan_to_goal(state)

    def _goal_plan_found(self):
        return bool(self.current_plan and self.current_plan.get("found") and self.current_plan.get("path"))

    def _visible_blocked_cells(self):
        if self.last_observation is None:
            return set()
        position = self.last_observation["position"]
        blocked = set()
        for direction, cell_state in self.last_observation["adjacent"].items():
            if cell_state != "blocked":
                continue
            blocked.add(self._action_target(position, DIRECTION_ACTION[direction]))
        return blocked

    def _blocked_cells(self):
        cells = set()
        for cell, action, status in self.occupancy_map.known_edges():
            if status != BLOCKED:
                continue
            target = self._action_target(cell, action)
            if (
                0 <= target[0] < self.planning_height
                and 0 <= target[1] < self.planning_width
            ):
                cells.add(target)
        return cells

    def _reachable_cells(self, start):
        start = tuple(int(x) for x in start)
        reachable = {start}
        queue = [start]
        while queue:
            current = queue.pop(0)
            for neighbor in self.occupancy_map.planning_neighbors(
                current, self.planning_height, self.planning_width
            ):
                target = tuple(neighbor["target"])
                if target in reachable:
                    continue
                reachable.add(target)
                queue.append(target)
        return reachable

    def _neighbor_cells(self, cell):
        neighbors = []
        for action in range(NAVIGATOR_ACTION_COUNT):
            target = self._action_target(cell, action)
            if (
                0 <= target[0] < self.planning_height
                and 0 <= target[1] < self.planning_width
            ):
                neighbors.append(target)
        return neighbors

    def _plan_to_cell(self, start, target):
        return plan_on_occupancy(
            self.occupancy_map,
            start,
            target,
            self.planning_height,
            self.planning_width,
        )

    def _select_recheck_plan(self, start):
        reachable = self._reachable_cells(start)
        visible_blocked = self._visible_blocked_cells()
        best = None
        for blocked_cell in sorted(self._blocked_cells()):
            if blocked_cell in visible_blocked or blocked_cell in self.rechecked_blocked_cells:
                continue
            viewpoints = [
                neighbor
                for neighbor in self._neighbor_cells(blocked_cell)
                if neighbor in reachable
            ]
            for viewpoint in viewpoints:
                if viewpoint == tuple(int(x) for x in start):
                    continue
                plan = self._plan_to_cell(start, viewpoint)
                if not plan.get("found") or not plan.get("path") or len(plan["path"]) < 2:
                    continue
                path_length = len(plan["path"])
                candidate = (path_length, blocked_cell, viewpoint, plan)
                if best is None or candidate[:3] < best[:3]:
                    best = candidate
        if best is None:
            return None, None
        _length, blocked_cell, _viewpoint, plan = best
        plan["goal"] = tuple(plan["path"][-1])
        return blocked_cell, plan

    def _prepare_recheck_if_needed(self, state):
        if self.goal_pos is None or tuple(int(x) for x in state) == self._planning_goal():
            self.recheck_plan = None
            self.recheck_target = None
            return
        if self._goal_plan_found():
            self.recheck_plan = None
            self.recheck_target = None
            self.rechecked_blocked_cells.clear()
            return

        self.rechecked_blocked_cells.update(self._visible_blocked_cells())
        if (
            self.recheck_plan
            and self.recheck_plan.get("found")
            and self.recheck_plan.get("path")
            and tuple(self.recheck_plan["path"][0]) == tuple(int(x) for x in state)
            and self.recheck_target not in self.rechecked_blocked_cells
        ):
            next_action = self.recheck_plan.get("next_action")
            if next_action is None or planned_edge_is_valid(
                self.occupancy_map,
                state,
                next_action,
                self.planning_height,
                self.planning_width,
            ):
                return

        target, plan = self._select_recheck_plan(state)
        if target is None and self._has_unseen_frontier_blocked(state):
            self.rechecked_blocked_cells.clear()
            self.rechecked_blocked_cells.update(self._visible_blocked_cells())
            target, plan = self._select_recheck_plan(state)
        self.recheck_target = target
        self.recheck_plan = plan

    def _frontier_blocked_cells(self, state):
        reachable = self._reachable_cells(state)
        frontier = set()
        for blocked_cell in self._blocked_cells():
            if any(neighbor in reachable for neighbor in self._neighbor_cells(blocked_cell)):
                frontier.add(blocked_cell)
        return frontier

    def _has_unseen_frontier_blocked(self, state):
        visible_blocked = self._visible_blocked_cells()
        return any(
            cell not in visible_blocked
            for cell in self._frontier_blocked_cells(state)
        )
