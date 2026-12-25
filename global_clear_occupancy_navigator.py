"""Global-clear occupancy navigator for the generality check.

This baseline uses the same public observation, goal, and planner as
LocalOccupancyNavigator. After a detected map change it wipes occupancy
memory, rebuilds the current view, and replans. Goal change keeps
memory, because the map itself did not change.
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
from occupancy_map import ACTION_DELTA, DIRECTION_ACTION, OccupancyMap
from occupancy_planner import next_planned_action, plan_on_occupancy, planned_edge_is_valid

NAVIGATOR_ACTION_COUNT = len(NAVIGATOR_ACTIONS)


class GlobalClearOccupancyNavigator:
    """Clear occupancy after a detected map change, then replan."""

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
        map_changed = bool(
            occupancy_update.get("conflict") or visible_update.get("conflict")
        )
        if last_action is not None and previous_state is not None:
            map_changed = map_changed or (position == previous_state)

        if map_changed:
            occupancy_update = self._wipe_and_rebuild_current_view(
                previous_state, last_action, position, adjacent
            )
            visible_update = occupancy_update

        self.last_occupancy_update = occupancy_update
        self.last_state = position
        self.last_observation = observation

        if last_action is not None:
            self._collect_replan_triggers_after_move(
                previous_state, last_action, position, occupancy_update
            )
        self._replan_after_visible_change(position, adjacent, visible_update)
        self._replan_if_needed(position)

    def _wipe_and_rebuild_current_view(
        self, previous_state, last_action, position, adjacent
    ):
        """Forget distant memory, then rebuild only the current view."""
        self.occupancy_map.reset()
        rebuilt = {"conflict": False, "updated": []}
        if last_action is not None and previous_state is not None:
            rebuilt = self.occupancy_map.observe_transition(
                previous_state, last_action, position, self.steps_count
            )
            if position == previous_state:
                self.occupancy_map.lock_blocked(
                    previous_state, last_action, self.steps_count
                )
        visible_update = self.occupancy_map.observe_adjacent(
            position, adjacent, self.steps_count
        )
        rebuilt = self._merge_occupancy_updates(rebuilt, visible_update)
        rebuilt["conflict"] = True
        self.current_plan = None
        self._request_replan("visible_occupancy_change")
        return rebuilt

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
