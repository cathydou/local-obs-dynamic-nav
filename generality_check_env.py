"""Configurable shelf-and-aisle environment for the generality check.

This environment is separate from the frozen Level-5 protocol.
Callers choose map size, change count, event steps, and block
placement. Each reset and step returns only the current position
and the four adjacent cells. The evaluator may still read the true
map to place events and to check that a path remains.
"""

import numpy as np
import gymnasium as gym

from navigator_interface import (
    NAVIGATOR_OBSERVATION_RANGE,
    NAVIGATOR_VISIBLE_CELL_STATES,
    NAVIGATOR_VISIBLE_DIRECTIONS,
    normalize_cell,
    normalize_map_bounds,
)
from occupancy_map import ACTION_DELTA, DIRECTION_ACTION

CHECK_TASKS = ("permanent_block", "temporary_block", "goal_change")
CHECK_BLOCK_TASKS = ("permanent_block", "temporary_block")
CHECK_BLOCK_RULES = (
    "first_shortest_path_cell_ahead",
    "random_open_cell_keeping_path",
    "random_current_path_cell_keeping_path",
    "random_route_cell_keeping_path",
)
CHECK_LAYOUT_RULES = (
    "regular_shelf_aisle",
    "random_shelf_aisle_keeping_path",
)
CHECK_GOAL_CHANGE_RULE = "random_reachable_aisle_cell"
CHECK_AISLE_SPACING = 3
CHECK_DEFAULT_START = (0, 0)


def last_aisle_index(limit):
    """Return the last aisle coordinate on one axis."""
    limit = int(limit)
    if limit <= 0:
        raise ValueError(f"Invalid map axis length: {limit}")
    return ((limit - 1) // CHECK_AISLE_SPACING) * CHECK_AISLE_SPACING


def default_check_goal(height, width):
    """Place the default goal on the last aisle cell of the map."""
    height, width = normalize_map_bounds(height, width)
    return (last_aisle_index(height), last_aisle_index(width))


def generate_shelf_aisle_map(height, width):
    """Build a shelf-and-aisle map. Aisles sit on rows/cols 0, 3, 6, ..."""
    height, width = normalize_map_bounds(height, width)
    maze = np.ones((height, width), dtype=np.int32)
    for row in range(height):
        for col in range(width):
            if row % CHECK_AISLE_SPACING == 0 or col % CHECK_AISLE_SPACING == 0:
                maze[row, col] = 0
    return maze


class GeneralityCheckEnv(gym.Env):
    """Shelf-and-aisle check environment with local observation."""

    ACTIONS = {
        0: np.array([-1, 0]),
        1: np.array([1, 0]),
        2: np.array([0, -1]),
        3: np.array([0, 1]),
    }

    def __init__(
        self,
        height,
        width,
        seed=None,
        task="permanent_block",
        start=CHECK_DEFAULT_START,
        goal=None,
        maze=None,
        event_steps=(12,),
        temporary_block_duration=8,
        block_rule="random_open_cell_keeping_path",
        block_max_distance=None,
        goal_change_min_distance=1,
        layout_rule="regular_shelf_aisle",
        layout_close_attempts=0,
        max_steps=400,
    ):
        super().__init__()

        self.height, self.width = normalize_map_bounds(height, width)
        if task not in CHECK_TASKS:
            raise ValueError(f"Unsupported check task: {task}")
        if block_rule not in CHECK_BLOCK_RULES:
            raise ValueError(f"Unsupported check block rule: {block_rule}")
        if layout_rule not in CHECK_LAYOUT_RULES:
            raise ValueError(f"Unsupported check layout rule: {layout_rule}")
        if NAVIGATOR_OBSERVATION_RANGE != 1:
            raise ValueError("Check observation range must be 1")
        if NAVIGATOR_VISIBLE_DIRECTIONS != ("up", "down", "left", "right"):
            raise ValueError("Check visible directions must be the four adjacent cells")
        if NAVIGATOR_VISIBLE_CELL_STATES != ("free", "blocked", "off_map"):
            raise ValueError("Check visible cell states must be free, blocked, or off_map")

        self.task = task
        self.block_rule = block_rule
        self.block_max_distance = (
            None if block_max_distance is None else int(block_max_distance)
        )
        if self.block_max_distance is not None and self.block_max_distance < 1:
            raise ValueError("Check block_max_distance must be at least 1")
        self.goal_change_min_distance = int(goal_change_min_distance)
        if self.goal_change_min_distance < 1:
            raise ValueError("Check goal_change_min_distance must be at least 1")
        self.layout_rule = layout_rule
        self.layout_close_attempts = int(layout_close_attempts)
        if self.layout_close_attempts < 0:
            raise ValueError("Check layout_close_attempts must be non-negative")
        self.max_steps = int(max_steps)
        if self.max_steps <= 0:
            raise ValueError(f"Invalid check max_steps: {max_steps}")
        self.temporary_block_duration = int(temporary_block_duration)
        if self.task == "temporary_block" and self.temporary_block_duration <= 0:
            raise ValueError("Temporary block duration must be positive")

        self.event_steps = self._normalize_event_steps(event_steps)
        self.start = normalize_cell(start, self.height, self.width)
        if goal is None:
            goal = default_check_goal(self.height, self.width)
        self.initial_goal = normalize_cell(goal, self.height, self.width)
        if self.start == self.initial_goal:
            raise ValueError("Check start and goal must be different cells")

        self.provided_maze = None
        if maze is not None:
            self.provided_maze = self._normalize_maze(maze)

        self.action_space = gym.spaces.Discrete(4)
        self.observation_space = gym.spaces.Dict(
            {
                "position": gym.spaces.Box(
                    low=np.array([0, 0], dtype=np.int32),
                    high=np.array([self.height - 1, self.width - 1], dtype=np.int32),
                    dtype=np.int32,
                ),
                "adjacent": gym.spaces.Dict(
                    {
                        direction: gym.spaces.Text(max_length=7)
                        for direction in NAVIGATOR_VISIBLE_DIRECTIONS
                    }
                ),
            }
        )

        self.STEP_PENALTY = -0.1
        self.COLLISION_PENALTY = -1.0
        self.GOAL_REWARD = 10.0

        self.np_random = np.random.default_rng(seed)

        self.current_pos = None
        self.previous_pos = None
        self.goal_pos = None
        self.obstacle_positions = set()
        self.maze = None

        self._steps = 0
        self.last_change_step = 0
        self.change_steps = []
        self.blocked_cells = []
        self.temporary_blocks = []
        self.maze_before_event = None
        self.previous_goal = None
        self.goal_changed = False
        self.applied_event_steps = set()
        self.reopened_cells = []

        self.episode_data = {
            "environment_updates": 0,
            "goal_changes": 0,
            "obstacle_changes": 0,
            "path_length": 0,
        }

        self.reset(seed=seed)

    def _normalize_event_steps(self, event_steps):
        if event_steps is None:
            raise ValueError("Check event_steps must be provided")
        steps = tuple(int(step) for step in event_steps)
        if not steps:
            raise ValueError("Check event_steps must contain at least one change")
        if len(set(steps)) != len(steps):
            raise ValueError(f"Check event_steps must be unique: {steps}")
        if tuple(sorted(steps)) != steps:
            raise ValueError(f"Check event_steps must be strictly increasing: {steps}")
        for step in steps:
            if step < 1 or step > self.max_steps:
                raise ValueError(
                    f"Check event step {step} is outside 1..{self.max_steps}"
                )
        return steps

    def _normalize_maze(self, maze):
        array = np.array(maze, dtype=np.int32)
        if array.shape != (self.height, self.width):
            raise ValueError(
                f"Check maze shape {array.shape} does not match "
                f"{(self.height, self.width)}"
            )
        if not np.isin(array, (0, 1)).all():
            raise ValueError("Check maze cells must be 0 for aisle or 1 for shelf")
        return array

    def _on_map(self, cell):
        row, col = self._cell_tuple(cell)
        return 0 <= row < self.height and 0 <= col < self.width

    def seed(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
        return [seed]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.maze = self.generate_maze()
        self.obstacle_positions = {
            (row, col)
            for row in range(self.height)
            for col in range(self.width)
            if self.maze[row, col] == 1
        }

        self.current_pos = np.array(self.start, dtype=np.int32)
        self.goal_pos = np.array(self.initial_goal, dtype=np.int32)
        if self.maze[tuple(self.current_pos)] == 1:
            raise RuntimeError("Check start must sit on an aisle cell")
        if self.maze[tuple(self.goal_pos)] == 1:
            raise RuntimeError("Check goal must sit on an aisle cell")

        path_exists, _ = self.bfs(self.current_pos, self.goal_pos, self.maze)
        if not path_exists:
            raise RuntimeError("Check map must keep a path from start to goal")
        if not self._agent_has_valid_move():
            raise RuntimeError("Check start must not be trapped")

        self._steps = 0
        self.previous_pos = self.current_pos.copy()
        self.last_change_step = 0
        self.change_steps = []
        self.blocked_cells = []
        self.temporary_blocks = []
        self.maze_before_event = None
        self.previous_goal = None
        self.goal_changed = False
        self.applied_event_steps = set()
        self.reopened_cells = []
        self.episode_data = {
            "environment_updates": 0,
            "goal_changes": 0,
            "obstacle_changes": 0,
            "path_length": 0,
        }

        return self.local_observation(), {}

    def step(self, action):
        self._steps += 1

        direction = self.ACTIONS[action]
        next_pos = self.current_pos + direction

        if not self._on_map(next_pos):
            self._apply_scheduled_changes()
            return self.local_observation(), self.COLLISION_PENALTY, False, {}, self._step_info()

        if self.maze[tuple(next_pos)] == 1:
            self._apply_scheduled_changes()
            return self.local_observation(), self.COLLISION_PENALTY, False, {}, self._step_info()

        self.current_pos = next_pos
        self._apply_scheduled_changes()

        reached_goal = np.array_equal(self.current_pos, self.goal_pos)
        done = reached_goal or self._steps >= self.max_steps

        old_distance = np.sum(np.abs(self.previous_pos - self.goal_pos))
        new_distance = np.sum(np.abs(self.current_pos - self.goal_pos))

        if reached_goal:
            reward = self.GOAL_REWARD
        else:
            reward = self.STEP_PENALTY + (old_distance - new_distance)

        self.previous_pos = self.current_pos.copy()

        return self.local_observation(), reward, done, {}, self._step_info()

    def generate_maze(self):
        if self.provided_maze is not None:
            return np.array(self.provided_maze, copy=True)
        maze = generate_shelf_aisle_map(self.height, self.width)
        if self.layout_rule == "regular_shelf_aisle":
            return maze
        return self._randomize_shelf_aisle_map(maze)

    def _randomize_shelf_aisle_map(self, maze):
        """Close extra aisle cells while keeping a start-to-goal path."""
        maze = np.array(maze, copy=True)
        start = self.start
        goal = self.initial_goal
        candidates = [
            (row, col)
            for row in range(self.height)
            for col in range(self.width)
            if maze[row, col] == 0 and (row, col) != start and (row, col) != goal
        ]
        order = list(self.np_random.permutation(len(candidates)))
        closed = 0
        for index in order:
            if closed >= self.layout_close_attempts:
                break
            cell = candidates[int(index)]
            maze[cell] = 1
            path_exists, _ = self.bfs(np.array(start), np.array(goal), maze)
            start_open = any(
                self._on_map((start[0] + drow, start[1] + dcol))
                and maze[start[0] + drow, start[1] + dcol] == 0
                for drow, dcol in ((-1, 0), (1, 0), (0, -1), (0, 1))
            )
            if path_exists and start_open and self._layout_supports_path_block(maze):
                closed += 1
            else:
                maze[cell] = 0
        path_exists, _ = self.bfs(np.array(start), np.array(goal), maze)
        if not path_exists:
            raise RuntimeError("Random check layout lost the path from start to goal")
        if not self._layout_supports_path_block(maze):
            raise RuntimeError("Random check layout must keep an alternate path around a route block")
        return maze

    def _layout_supports_path_block(self, maze):
        path_exists, path = self.bfs(np.array(self.start), np.array(self.initial_goal), maze)
        if not path_exists or len(path) < 3:
            return False
        for cell in path[1:-1]:
            probe = np.array(maze, copy=True)
            probe[tuple(int(x) for x in cell)] = 1
            still_open, _ = self.bfs(np.array(self.start), np.array(self.initial_goal), probe)
            if still_open:
                return True
        return False

    def find_empty_position(self):
        while True:
            pos = np.array(
                [
                    self.np_random.integers(0, self.height),
                    self.np_random.integers(0, self.width),
                ]
            )
            if self.maze[tuple(pos)] == 0:
                return pos

    def _step_info(self):
        return {
            "goal_pos": self._cell_tuple(self.goal_pos),
            "goal_changed": self.goal_changed and self.last_change_step == self._steps,
        }

    def local_observation(self):
        """Return position and the four adjacent cells. Do not include the maze."""
        adjacent = {}
        for direction in NAVIGATOR_VISIBLE_DIRECTIONS:
            adjacent[direction] = self._adjacent_cell_state(direction)
        return {
            "position": np.array(self.current_pos, copy=True),
            "adjacent": adjacent,
        }

    def _adjacent_cell_state(self, direction):
        action = DIRECTION_ACTION[direction]
        next_pos = self.current_pos + self.ACTIONS[action]
        if not self._on_map(next_pos):
            return "off_map"
        if self.maze[tuple(next_pos)] == 1:
            return "blocked"
        return "free"

    def _apply_scheduled_changes(self):
        if self.task == "temporary_block":
            due = [
                item
                for item in self.temporary_blocks
                if (not item["reopened"]) and item["reopen_step"] == self._steps
            ]
            for item in due:
                self._reopen_temporary_block(item)

        if self._steps not in self.event_steps:
            return
        if self._steps in self.applied_event_steps:
            raise RuntimeError(f"Check event already applied at step {self._steps}")

        if self.task in CHECK_BLOCK_TASKS:
            self.update_environment()
        elif self.task == "goal_change":
            self._apply_goal_change()
        else:
            raise RuntimeError(f"Unsupported check task: {self.task}")
        self.applied_event_steps.add(self._steps)

    def _cell_tuple(self, cell):
        return tuple(int(x) for x in cell)

    def _shortest_path(self):
        path_exists, path = self.bfs(self.current_pos, self.goal_pos, self.maze)
        if not path_exists:
            raise RuntimeError("Check map lost the path from agent to goal")
        return [self._cell_tuple(cell) for cell in path]

    def _open_aisle_cells(self):
        current_cell = self._cell_tuple(self.current_pos)
        goal_cell = self._cell_tuple(self.goal_pos)
        cells = []
        for row in range(self.height):
            for col in range(self.width):
                cell = (row, col)
                if self.maze[cell] == 1:
                    continue
                if cell == current_cell or cell == goal_cell:
                    continue
                cells.append(cell)
        return cells

    def _cell_keeps_path(self, cell):
        probe = np.array(self.maze, copy=True)
        probe[cell] = 1
        path_exists, _ = self.bfs(self.current_pos, self.goal_pos, probe)
        return path_exists

    def _select_block_cell(self):
        current_cell = self._cell_tuple(self.current_pos)
        goal_cell = self._cell_tuple(self.goal_pos)

        if self.block_rule == "first_shortest_path_cell_ahead":
            path = self._shortest_path()
            if len(path) < 2:
                raise RuntimeError("Check block needs a path cell ahead of the agent")
            blocked_cell = path[1]
            if blocked_cell == current_cell or blocked_cell == goal_cell:
                raise RuntimeError("Check block cannot close the current cell or the goal")
            if self.maze[blocked_cell] == 1:
                raise RuntimeError("Check block target must be an open aisle cell")
            if not self._cell_keeps_path(blocked_cell):
                raise RuntimeError("Check block must leave an alternate path to the goal")
            return blocked_cell

        if self.block_rule in (
            "random_current_path_cell_keeping_path",
            "random_route_cell_keeping_path",
        ):
            path = self._shortest_path()
            route_cells = []
            seen = set()
            for cell in path[1:-1]:
                if cell not in seen:
                    route_cells.append(cell)
                    seen.add(cell)
                if self.block_rule == "random_route_cell_keeping_path":
                    for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        neighbor = (cell[0] + delta_row, cell[1] + delta_col)
                        if neighbor in seen:
                            continue
                        if not self._on_map(neighbor):
                            continue
                        if self.maze[neighbor] == 1:
                            continue
                        route_cells.append(neighbor)
                        seen.add(neighbor)
            valid_route_cells = [
                cell
                for cell in route_cells
                if cell != current_cell
                and cell != goal_cell
                and self.maze[cell] == 0
                and self._cell_keeps_path(cell)
            ]
            nearby_route_cells = [
                cell
                for cell in valid_route_cells
                if (
                    self.block_max_distance is None
                    or abs(cell[0] - current_cell[0]) + abs(cell[1] - current_cell[1])
                    <= self.block_max_distance
                )
            ]
            if nearby_route_cells:
                candidates = nearby_route_cells
            else:
                candidates = valid_route_cells
            if not candidates:
                raise RuntimeError("Check block found no route cell that keeps a path")
            index = int(self.np_random.integers(0, len(candidates)))
            return candidates[index]

        candidates = [
            cell for cell in self._open_aisle_cells() if self._cell_keeps_path(cell)
        ]
        if not candidates:
            raise RuntimeError("Check block found no open cell that keeps a path")
        index = int(self.np_random.integers(0, len(candidates)))
        return candidates[index]

    def update_environment(self):
        """Close one aisle cell at a scheduled event step."""
        if self.task not in CHECK_BLOCK_TASKS:
            raise RuntimeError(f"Unsupported check task: {self.task}")
        if self._steps not in self.event_steps:
            raise RuntimeError("Check block must fire at a scheduled event step")

        self.maze_before_event = np.array(self.maze, copy=True)
        blocked_cell = self._select_block_cell()
        self.maze[blocked_cell] = 1
        self.blocked_cells.append(blocked_cell)
        self.obstacle_positions.add(blocked_cell)

        if self.task == "temporary_block":
            reopen_step = self._steps + self.temporary_block_duration
            self.temporary_blocks.append(
                {
                    "cell": blocked_cell,
                    "block_step": self._steps,
                    "reopen_step": reopen_step,
                    "reopened": False,
                }
            )

        self._ensure_path_exists()
        self._ensure_agent_not_trapped()

        self.episode_data["environment_updates"] += 1
        self.episode_data["obstacle_changes"] += 1
        self.last_change_step = self._steps
        self.change_steps.append(self._steps)

    def _reopen_temporary_block(self, item):
        """Reopen one temporary blockage after its duration."""
        if self.task != "temporary_block":
            raise RuntimeError("Only temporary_block can reopen a blocked cell")
        if item["reopened"]:
            raise RuntimeError("Temporary block already reopened")
        if self.maze[item["cell"]] != 1:
            raise RuntimeError("Temporary block cell must stay closed until reopen")

        self.maze[item["cell"]] = 0
        self.obstacle_positions.discard(item["cell"])
        item["reopened"] = True
        self.reopened_cells.append(item["cell"])

        self._ensure_path_exists()
        self._ensure_agent_not_trapped()

        self.episode_data["environment_updates"] += 1
        self.episode_data["obstacle_changes"] += 1
        self.last_change_step = self._steps
        self.change_steps.append(self._steps)

    def _select_new_goal(self):
        current_cell = self._cell_tuple(self.current_pos)
        current_goal = self._cell_tuple(self.goal_pos)
        candidates = []
        for row in range(self.height):
            for col in range(self.width):
                candidate = (row, col)
                if candidate == current_cell or candidate == current_goal:
                    continue
                if self.maze[candidate] == 1:
                    continue
                path_exists, _ = self.bfs(
                    self.current_pos, np.array(candidate), self.maze
                )
                distance = abs(candidate[0] - current_cell[0]) + abs(
                    candidate[1] - current_cell[1]
                )
                if path_exists and distance >= self.goal_change_min_distance:
                    candidates.append(candidate)
        if not candidates:
            raise RuntimeError("Check goal change found no valid pickup candidate")
        index = int(self.np_random.integers(0, len(candidates)))
        return candidates[index]

    def _apply_goal_change(self):
        """Move the pickup goal and keep the shelf map unchanged."""
        if self.task != "goal_change":
            raise RuntimeError("Only goal_change can move the pickup goal")
        if self._steps not in self.event_steps:
            raise RuntimeError("Goal change must fire at a scheduled event step")

        self.maze_before_event = np.array(self.maze, copy=True)
        self.previous_goal = self._cell_tuple(self.goal_pos)
        new_goal = self._select_new_goal()
        self.goal_pos = np.array(new_goal, dtype=np.int32)
        self.goal_changed = True

        if not np.array_equal(self.maze, self.maze_before_event):
            raise RuntimeError("Goal change must leave the shelf map unchanged")
        self._ensure_path_exists()
        self._ensure_agent_not_trapped()

        self.episode_data["environment_updates"] += 1
        self.episode_data["goal_changes"] += 1
        self.last_change_step = self._steps
        self.change_steps.append(self._steps)

    def bfs(self, start, goal, maze):
        """Breadth-first search used only by the evaluator."""
        start = np.array(start)
        goal = np.array(goal)
        if np.array_equal(start, goal):
            return True, [start]

        visited = set()
        queue = [(start, [start])]
        visited.add(tuple(start))

        while queue:
            current, path = queue.pop(0)

            for action in self.ACTIONS.values():
                next_pos = current + action
                next_pos_tuple = tuple(int(x) for x in next_pos)

                if not self._on_map(next_pos):
                    continue
                if maze[tuple(next_pos)] == 1:
                    continue
                if next_pos_tuple in visited:
                    continue

                if np.array_equal(next_pos, goal):
                    return True, path + [next_pos]

                visited.add(next_pos_tuple)
                queue.append((next_pos, path + [next_pos]))

        return False, []

    def _ensure_path_exists(self):
        path_exists, _ = self.bfs(self.current_pos, self.goal_pos, self.maze)
        if not path_exists:
            raise RuntimeError("Check map lost the path from agent to goal")

    def get_optimal_path_length(self):
        if np.array_equal(self.current_pos, self.goal_pos):
            return 0

        visited = set()
        queue = [(self._cell_tuple(self.current_pos), 0)]
        visited.add(self._cell_tuple(self.current_pos))

        while queue:
            pos, dist = queue.pop(0)
            for delta_row, delta_col in ACTION_DELTA.values():
                next_pos = (pos[0] + delta_row, pos[1] + delta_col)
                if not self._on_map(next_pos):
                    continue
                if self.maze[next_pos] == 1 or next_pos in visited:
                    continue
                if next_pos == self._cell_tuple(self.goal_pos):
                    return dist + 1
                visited.add(next_pos)
                queue.append((next_pos, dist + 1))

        return float("inf")

    def get_current_metrics(self):
        return {
            "goal_changes": self.episode_data["goal_changes"],
            "obstacle_changes": self.episode_data["obstacle_changes"],
            "path_length": self.get_optimal_path_length(),
            "environment_stability": 1.0 / (1.0 + self.episode_data["environment_updates"]),
            "current_distance": (
                abs(int(self.current_pos[0]) - int(self.goal_pos[0]))
                + abs(int(self.current_pos[1]) - int(self.goal_pos[1]))
            ),
            "obstacle_density": len(self.obstacle_positions) / (self.height * self.width),
            "map_kind": "shelf_aisle",
            "steps_since_last_change": self._steps - self.last_change_step,
        }

    def _agent_has_valid_move(self):
        for action in self.ACTIONS.values():
            next_pos = self.current_pos + action
            if self._on_map(next_pos) and self.maze[tuple(next_pos)] == 0:
                return True
        return False

    def _ensure_agent_not_trapped(self):
        if not self._agent_has_valid_move():
            raise RuntimeError("Check agent is trapped on the shelf map")
