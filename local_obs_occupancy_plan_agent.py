import numpy as np

from navigator_interface import (
    NAVIGATOR_REPLAN_TRIGGERS,
    normalize_map_bounds,
    normalize_observation,
)
from occupancy_map import (
    ACTION_DELTA,
    DIRECTION_ACTION,
    OccupancyMap,
)
from occupancy_planner import next_planned_action, plan_on_occupancy, planned_edge_is_valid


class LocalObsOccupancyPlanAgent:
    """Planner that updates occupancy from local observation first."""

    def __init__(self, action_space, height, width):
        self.action_space = action_space
        self.goal_pos = None
        self.steps_count = 0
        self.last_occupancy_update = {"conflict": False, "updated": []}
        self.visited_cells = set()
        self.planning_height, self.planning_width = normalize_map_bounds(height, width)
        self.last_observation_adjacent = None
        self.current_plan = None
        self.replan_count = 0
        self.last_replan_step = None
        self.last_replan_triggers = ()
        self.pending_replan_triggers = set()
        self.last_state = None
        self.occupancy_map = OccupancyMap(
            action_space.n, self.planning_height, self.planning_width
        )
        self.env_change_detected = False
        self.last_env_change_step = 0

    def _split_observation(self, observation):
        normalized = normalize_observation(
            observation, self.planning_height, self.planning_width
        )
        position = np.array(normalized["position"], copy=True)
        return position, dict(normalized["adjacent"])

    def _merge_occupancy_updates(self, first, second):
        return {
            "conflict": bool(first.get("conflict") or second.get("conflict")),
            "updated": list(first.get("updated") or []) + list(second.get("updated") or []),
        }

    def _apply_local_observation(self, position, adjacent):
        visible_update = self.occupancy_map.observe_adjacent(
            position, adjacent, self.steps_count
        )
        if visible_update["conflict"]:
            self.last_occupancy_update = self._merge_occupancy_updates(
                self.last_occupancy_update, visible_update
            )
            self.env_change_detected = True
            self.last_env_change_step = self.steps_count
        elif visible_update["updated"]:
            self.last_occupancy_update = self._merge_occupancy_updates(
                self.last_occupancy_update, visible_update
            )
        return visible_update

    def _visible_blocked_actions(self, adjacent):
        return {
            DIRECTION_ACTION[direction]
            for direction, cell_state in adjacent.items()
            if cell_state in ("blocked", "off_map")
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

    def select_action(self, observation):
        """Follow the occupancy plan. Return None when no path exists."""
        state, adjacent = self._split_observation(observation)
        visible_update = self._apply_local_observation(state, adjacent)
        self.last_observation_adjacent = adjacent
        self._replan_after_visible_change(state, adjacent, visible_update)
        self.last_state = tuple(int(x) for x in state)
        self.visited_cells.add(self.last_state)

        if self.goal_pos is not None and self.last_state == tuple(
            int(x) for x in self.goal_pos
        ):
            return None

        visible_blocked_actions = self._visible_blocked_actions(adjacent)
        planned_action = self._next_occupancy_plan_action(state)
        if planned_action is not None and planned_action not in visible_blocked_actions:
            return planned_action
        if planned_action in visible_blocked_actions:
            self._request_replan("visible_occupancy_change")
            self._replan_to_goal(state)
            planned_action = next_planned_action(self.current_plan)
            if (
                planned_action is not None
                and planned_action not in visible_blocked_actions
            ):
                return planned_action
        return None

    def learn(self, state, action, reward, next_state, done, steps):
        """Update occupancy from the move result and the new local observation."""
        state, _ = self._split_observation(state)
        next_state, next_adjacent = self._split_observation(next_state)
        # Collision remains fallback confirmation. Local observation then
        # updates the four adjacent cells from the new position.
        self.steps_count += 1
        occupancy_update = self.occupancy_map.observe_transition(
            state, action, next_state, self.steps_count
        )
        visible_update = self.occupancy_map.observe_adjacent(
            next_state, next_adjacent, self.steps_count
        )
        occupancy_update = self._merge_occupancy_updates(
            occupancy_update, visible_update
        )
        self.last_occupancy_update = occupancy_update
        self.last_observation_adjacent = next_adjacent
        if tuple(int(x) for x in state) == tuple(int(x) for x in next_state):
            self.occupancy_map.lock_blocked(state, action, self.steps_count)
        if occupancy_update["conflict"]:
            if tuple(int(x) for x in state) == tuple(int(x) for x in next_state):
                self.occupancy_map.lock_blocked(state, action, self.steps_count)
            self.env_change_detected = True
            self.last_env_change_step = self.steps_count

        self.last_state = tuple(int(x) for x in next_state)
        self._collect_replan_triggers_after_learn(
            state, action, next_state, occupancy_update
        )
        self._replan_after_visible_change(
            next_state, next_adjacent, visible_update
        )
        self._replan_if_needed(next_state)

    def set_goal_position(self, goal_pos):
        """Goal change replans and keeps the occupancy already seen or remembered."""
        new_goal = np.array(goal_pos)
        goal_changed = (
            self.goal_pos is not None
            and not np.array_equal(self.goal_pos, new_goal)
        )
        remembered = list(self.occupancy_map.known_edges())
        self.goal_pos = new_goal
        if goal_changed:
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
                and tuple(self.current_plan["path"][-1]) != tuple(int(x) for x in new_goal)
            ):
                raise RuntimeError("Goal change must replan to the new goal")

    def begin_episode(self):
        """新 episode 对应新地图，清空上一局的局部占用记忆。"""
        self.occupancy_map.reset()
        self.last_occupancy_update = {"conflict": False, "updated": []}
        self.visited_cells = set()
        self.steps_count = 0
        self.current_plan = None
        self.replan_count = 0
        self.last_replan_step = None
        self.last_replan_triggers = ()
        self.pending_replan_triggers = set()
        self.last_state = None
        self.last_observation_adjacent = None
        self.env_change_detected = False
        self.last_env_change_step = 0
        self._request_replan("episode_start")

    def known_occupancy_edges(self):
        """返回当前已记录的占用边，供评测统计过期记忆。"""
        return self.occupancy_map.known_edges()

    def query_needs_recheck(self, state, action):
        """查询该方向的 blocked 记忆是否需要再观察一次。"""
        return self.occupancy_map.needs_recheck(state, action)

    def query_locked_blocked(self, state, action):
        """查询该方向是否已确认堵住，且当前不应再当作可走方向。"""
        return self.occupancy_map.is_locked_blocked(state, action)

    def _action_target(self, state, action):
        delta_row, delta_col = ACTION_DELTA[int(action)]
        return (int(state[0]) + delta_row, int(state[1]) + delta_col)

    def query_occupancy(self, state, action):
        """查询某个方向当前是 unknown、free 还是 blocked。"""
        return self.occupancy_map.get_status(state, action)

    def query_occupancy_step(self, state, action):
        """查询该方向记忆最后一次被确认的步数；未知则返回 None。"""
        return self.occupancy_map.get_confirmed_step(state, action)

    def query_cell_occupancy(self, state):
        """查询当前格子四个方向的占用状态和确认步数。"""
        return self.occupancy_map.query_cell(state)

    def query_walkable_for_planning(self, state, action):
        """规划器查询：未知和可通行可走，堵住不可走，待复查的堵住边也不可走。"""
        return self.occupancy_map.is_walkable_for_planning(state, action)

    def query_planning_neighbors(self, state, height, width):
        """规划器只从智能体自己的占用图读取可走邻接边。"""
        return self.occupancy_map.planning_neighbors(state, height, width)

    def query_planning_cell(self, state, height, width):
        """规划器查询一个格子的占用状态、复查标记和是否可走。"""
        return self.occupancy_map.planning_query_cell(state, height, width)

    def query_current_plan(self):
        """返回当前占用图规划；尚未规划时返回 None。"""
        return self.current_plan

    def query_last_replan_triggers(self):
        """返回最近一次重规划的触发条件。"""
        return self.last_replan_triggers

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

    def _collect_replan_triggers_after_learn(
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

    def _next_occupancy_plan_action(self, state):
        if self.goal_pos is None:
            return None
        self._replan_if_needed(state)
        return next_planned_action(self.current_plan)
