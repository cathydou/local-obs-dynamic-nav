"""Shelf-and-aisle environment for the harder-scenario check.

Copied from the generality-check environment, then changed so one
event can close more than one aisle cell, temporary blocks can
overlap and reopen on their own timers, and one event can move the
goal and then close a cell. This environment is
separate from the frozen Level-5 protocol and from the frozen
generality check. Callers choose map size, event steps, and block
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

HARD_TASKS = ("multi_block", "overlapping_temporary", "block_and_goal_change")
HARD_BLOCK_TASKS = ("multi_block", "overlapping_temporary", "block_and_goal_change")
HARD_TEMPORARY_TASKS = ("overlapping_temporary",)
HARD_MIXED_TASKS = ("block_and_goal_change",)
HARD_BLOCK_RULES = (
    "first_shortest_path_cell_ahead",
    "random_open_cell_keeping_path",
    "random_current_path_cell_keeping_path",
    "random_route_cell_keeping_path",
)
HARD_LAYOUT_RULES = (
    "regular_shelf_aisle",
    "random_shelf_aisle_keeping_path",
)
HARD_AISLE_SPACING = 3
HARD_DEFAULT_START = (0, 0)
HARD_DEFAULT_BLOCKS_PER_EVENT = 2


def last_aisle_index(limit):
    """Return the last aisle coordinate on one axis."""
    limit = int(limit)
    if limit <= 0:
        raise ValueError(f"Invalid map axis length: {limit}")
    return ((limit - 1) // HARD_AISLE_SPACING) * HARD_AISLE_SPACING


def default_hard_goal(height, width):
    """Place the default goal on the last aisle cell of the map."""
    height, width = normalize_map_bounds(height, width)
    return (last_aisle_index(height), last_aisle_index(width))


def generate_shelf_aisle_map(height, width):
    """Build a shelf-and-aisle map. Aisles sit on rows/cols 0, 3, 6, ..."""
    height, width = normalize_map_bounds(height, width)
    maze = np.ones((height, width), dtype=np.int32)
    for row in range(height):
        for col in range(width):
            if row % HARD_AISLE_SPACING == 0 or col % HARD_AISLE_SPACING == 0:
                maze[row, col] = 0
    return maze


class HardCheckEnv(gym.Env):
    """Shelf-and-aisle hard-check environment with local observation."""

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
        task="multi_block",
        start=HARD_DEFAULT_START,
        goal=None,
        maze=None,
        event_steps=(12,),
        temporary_block_duration=8,
        block_rule="random_open_cell_keeping_path",
        block_max_distance=None,
        blocks_per_event=HARD_DEFAULT_BLOCKS_PER_EVENT,
        goal_change_min_distance=1,
        layout_rule="regular_shelf_aisle",
        layout_close_attempts=0,
        max_steps=400,
    ):
        super().__init__()

        self.height, self.width = normalize_map_bounds(height, width)
        if task not in HARD_TASKS:
            raise ValueError(f"Unsupported hard-check task: {task}")
        if block_rule not in HARD_BLOCK_RULES:
            raise ValueError(f"Unsupported hard-check block rule: {block_rule}")
        if layout_rule not in HARD_LAYOUT_RULES:
            raise ValueError(f"Unsupported hard-check layout rule: {layout_rule}")
        if NAVIGATOR_OBSERVATION_RANGE != 1:
            raise ValueError("Hard-check observation range must be 1")
        if NAVIGATOR_VISIBLE_DIRECTIONS != ("up", "down", "left", "right"):
            raise ValueError("Hard-check visible directions must be the four adjacent cells")
        if NAVIGATOR_VISIBLE_CELL_STATES != ("free", "blocked", "off_map"):
            raise ValueError("Hard-check visible cell states must be free, blocked, or off_map")

        self.task = task
        self.block_rule = block_rule
        self.block_max_distance = (
            None if block_max_distance is None else int(block_max_distance)
        )
        if self.block_max_distance is not None and self.block_max_distance < 1:
            raise ValueError("Hard-check block_max_distance must be at least 1")
        self.blocks_per_event = int(blocks_per_event)
        if self.blocks_per_event < 1:
            raise ValueError("Hard-check blocks_per_event must be at least 1")
        self.goal_change_min_distance = int(goal_change_min_distance)
        if self.goal_change_min_distance < 1:
            raise ValueError("Hard-check goal_change_min_distance must be at least 1")
        self.layout_rule = layout_rule
        self.layout_close_attempts = int(layout_close_attempts)
        if self.layout_close_attempts < 0:
            raise ValueError("Hard-check layout_close_attempts must be non-negative")
        self.max_steps = int(max_steps)
        if self.max_steps <= 0:
            raise ValueError(f"Invalid hard-check max_steps: {max_steps}")
        self.temporary_block_duration = int(temporary_block_duration)
        if self.task in HARD_TEMPORARY_TASKS and self.temporary_block_duration <= 0:
            raise ValueError("Temporary block duration must be positive")
        if self.task == "overlapping_temporary" and self.blocks_per_event != 1:
            raise ValueError("overlapping_temporary must close one cell per event")
        if self.task == "block_and_goal_change" and self.blocks_per_event != 1:
            raise ValueError("block_and_goal_change must close one cell per event")

        self.event_steps = self._normalize_event_steps(event_steps)
        if (
            self.task == "overlapping_temporary"
            and len(self.event_steps) >= 2
            and self.temporary_block_duration
            <= min(
                self.event_steps[index + 1] - self.event_steps[index]
                for index in range(len(self.event_steps) - 1)
            )
        ):
            raise ValueError(
                "overlapping_temporary duration must be longer than the event interval"
            )
        self.start = normalize_cell(start, self.height, self.width)
        if goal is None:
            goal = default_hard_goal(self.height, self.width)
        self.initial_goal = normalize_cell(goal, self.height, self.width)
        if self.start == self.initial_goal:
            raise ValueError("Hard-check start and goal must be different cells")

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
        self.last_blocked_cells = ()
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
        if type(cell) is tuple:
            row, col = cell
        else:
            row, col = int(cell[0]), int(cell[1])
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
        self.last_blocked_cells = ()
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
            if path_exists and start_open and self._layout_supports_multi_block(maze):
                closed += 1
            else:
                maze[cell] = 0
        path_exists, _ = self.bfs(np.array(start), np.array(goal), maze)
        if not path_exists:
            raise RuntimeError("Random hard-check layout lost the path from start to goal")
        if not self._layout_supports_multi_block(maze):
            raise RuntimeError(
                "Random hard-check layout must keep an alternate path after "
                f"{self.blocks_per_event} route blocks"
            )
        if not self._map_supports_route_blocks(
            maze, goal, start=start, horizon=self._event_horizon()
        ):
            raise RuntimeError(
                "Random hard-check layout must leave a path-keeping route block "
                "from every cell reachable before the first event"
            )
        return maze

    def _route_block_candidates(self, maze, start, goal):
        path_exists, path = self.bfs(np.array(start), np.array(goal), maze)
        if not path_exists or len(path) < 2:
            return []
        start_cell = self._cell_tuple(start)
        goal_cell = self._cell_tuple(goal)
        candidates = []
        seen = set()
        for cell in path:
            cell = self._cell_tuple(cell)
            if cell != start_cell and cell != goal_cell and cell not in seen:
                candidates.append(cell)
                seen.add(cell)
            for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                neighbor = (cell[0] + delta_row, cell[1] + delta_col)
                if neighbor in seen:
                    continue
                if not self._on_map(neighbor):
                    continue
                if maze[neighbor] == 1:
                    continue
                candidates.append(neighbor)
                seen.add(neighbor)
        return [
            cell
            for cell in candidates
            if cell != start_cell and cell != goal_cell and maze[cell] == 0
        ]

    def _maze_keeps_path_after_closing(self, maze, start, goal, cell):
        probe = np.array(maze, copy=True)
        probe[cell] = 1
        path_exists, _ = self.bfs(np.array(start), np.array(goal), probe)
        return path_exists

    def _layout_supports_multi_block(self, maze, remaining=None, start=None, goal=None):
        if remaining is None:
            remaining = self._required_simultaneous_blocks()
        if start is None:
            start = self.start
        if goal is None:
            goal = self.initial_goal
        if remaining <= 0:
            path_exists, _ = self.bfs(np.array(start), np.array(goal), maze)
            return path_exists
        for cell in self._route_block_candidates(maze, start, goal):
            if not self._maze_keeps_path_after_closing(maze, start, goal, cell):
                continue
            probe = np.array(maze, copy=True)
            probe[cell] = 1
            if self._layout_supports_multi_block(probe, remaining - 1, start, goal):
                return True
        return False

    def _as_closed(self, closed):
        if closed is None:
            return None
        if isinstance(closed, frozenset):
            return closed
        return frozenset((closed,))

    def _maze_closed(self, maze, cell, closed=None):
        if maze[cell] == 1:
            return True
        closed_cells = self._as_closed(closed)
        return closed_cells is not None and cell in closed_cells

    def _maze_path(self, maze, start, goal, closed=None):
        start = start if type(start) is tuple else (int(start[0]), int(start[1]))
        goal = goal if type(goal) is tuple else (int(goal[0]), int(goal[1]))
        if start == goal:
            return [start]
        closed_cells = self._as_closed(closed)
        if maze[start] == 1 or maze[goal] == 1:
            return None
        if closed_cells is not None and (start in closed_cells or goal in closed_cells):
            return None
        height = self.height
        width = self.width
        parent = {start: None}
        queue = [start]
        head = 0
        found = False
        goal_row, goal_col = goal
        while head < len(queue):
            row, col = queue[head]
            head += 1
            for next_row, next_col in (
                (row - 1, col),
                (row + 1, col),
                (row, col - 1),
                (row, col + 1),
            ):
                if next_row < 0 or next_row >= height or next_col < 0 or next_col >= width:
                    continue
                neighbor = (next_row, next_col)
                if neighbor in parent or maze[next_row, next_col] == 1:
                    continue
                if closed_cells is not None and neighbor in closed_cells:
                    continue
                parent[neighbor] = (row, col)
                if next_row == goal_row and next_col == goal_col:
                    found = True
                    break
                queue.append(neighbor)
            if found:
                break
        if not found:
            return None
        path = [goal]
        while path[-1] != start:
            path.append(parent[path[-1]])
        path.reverse()
        return path

    def _maze_reaches(self, maze, start, goal, closed=None):
        start = start if type(start) is tuple else (int(start[0]), int(start[1]))
        goal = goal if type(goal) is tuple else (int(goal[0]), int(goal[1]))
        if start == goal:
            return True
        closed_cells = self._as_closed(closed)
        if maze[start] == 1 or maze[goal] == 1:
            return False
        if closed_cells is not None and (start in closed_cells or goal in closed_cells):
            return False
        height = self.height
        width = self.width
        visited = {start}
        queue = [start]
        head = 0
        goal_row, goal_col = goal
        while head < len(queue):
            row, col = queue[head]
            head += 1
            for next_row, next_col in (
                (row - 1, col),
                (row + 1, col),
                (row, col - 1),
                (row, col + 1),
            ):
                if next_row < 0 or next_row >= height or next_col < 0 or next_col >= width:
                    continue
                neighbor = (next_row, next_col)
                if neighbor in visited or maze[next_row, next_col] == 1:
                    continue
                if closed_cells is not None and neighbor in closed_cells:
                    continue
                if next_row == goal_row and next_col == goal_col:
                    return True
                visited.add(neighbor)
                queue.append(neighbor)
        return False

    def _maze_route_candidates(self, maze, start, goal, closed=None):
        path = self._maze_path(maze, start, goal, closed=closed)
        if path is None or len(path) < 2:
            return []
        start_cell = self._cell_tuple(start)
        goal_cell = self._cell_tuple(goal)
        candidates = []
        seen = set()
        for cell in path:
            if cell != start_cell and cell != goal_cell and cell not in seen:
                candidates.append(cell)
                seen.add(cell)
            if self.block_rule == "random_route_cell_keeping_path":
                for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    neighbor = (cell[0] + delta_row, cell[1] + delta_col)
                    if neighbor in seen:
                        continue
                    if not self._on_map(neighbor) or self._maze_closed(maze, neighbor, closed):
                        continue
                    candidates.append(neighbor)
                    seen.add(neighbor)
        return [
            cell
            for cell in candidates
            if cell != start_cell
            and cell != goal_cell
            and not self._maze_closed(maze, cell, closed)
        ]

    def _position_supports_route_blocks(self, maze, start, goal, remaining):
        if remaining <= 0:
            return self._maze_path(maze, start, goal) is not None
        for cell in self._maze_route_candidates(maze, start, goal):
            probe = np.array(maze, copy=True)
            probe[cell] = 1
            if self._maze_path(probe, start, goal) is None:
                continue
            if self._position_supports_route_blocks(probe, start, goal, remaining - 1):
                return True
        return False

    def _reachable_open_cells_on(self, maze, start, closed=None):
        start = self._cell_tuple(start)
        visited = {start}
        queue = [start]
        head = 0
        while head < len(queue):
            row, col = queue[head]
            head += 1
            for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                neighbor = (row + delta_row, col + delta_col)
                if neighbor in visited or not self._on_map(neighbor):
                    continue
                if self._maze_closed(maze, neighbor, closed):
                    continue
                visited.add(neighbor)
                queue.append(neighbor)
        return visited

    def _cells_within_steps(self, maze, start, max_steps, closed=None):
        start = self._cell_tuple(start)
        reached = {start: 0}
        queue = [start]
        head = 0
        while head < len(queue):
            row, col = queue[head]
            head += 1
            dist = reached[(row, col)]
            if dist >= max_steps:
                continue
            for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                neighbor = (row + delta_row, col + delta_col)
                if neighbor in reached or not self._on_map(neighbor):
                    continue
                if self._maze_closed(maze, neighbor, closed):
                    continue
                reached[neighbor] = dist + 1
                queue.append(neighbor)
        return set(reached)

    def _event_horizon(self):
        if len(self.event_steps) < 2:
            return 6
        return min(
            self.event_steps[index + 1] - self.event_steps[index]
            for index in range(len(self.event_steps) - 1)
        )

    def _position_has_route_block(self, maze, start, goal, closed=None):
        start_cell = self._cell_tuple(start)
        goal_cell = self._cell_tuple(goal)
        if start_cell == goal_cell:
            return True
        if not self._maze_reaches(maze, start_cell, goal_cell, closed=closed):
            return False
        closed_cells = self._as_closed(closed)
        for cell in self._maze_route_candidates(maze, start_cell, goal_cell, closed=closed):
            probe_closed = frozenset((cell,)) if closed_cells is None else closed_cells | {cell}
            if self._maze_reaches(maze, start_cell, goal_cell, closed=probe_closed):
                return True
        return False

    def _all_reachable_cells_have_route_block(self, maze, start, goal):
        goal_cell = self._cell_tuple(goal)
        for cell in self._reachable_open_cells_on(maze, start):
            if cell == goal_cell:
                continue
            if not self._position_has_route_block(maze, cell, goal_cell):
                return False
        return True

    def _map_supports_route_blocks(self, maze, goal, remaining=None, start=None, horizon=None, closed=None):
        goal_cell = self._cell_tuple(goal)
        if start is None:
            start = self._cell_tuple(self.current_pos) if self.current_pos is not None else self.start
        if horizon is None:
            horizon = self._event_horizon()
        for cell in self._cells_within_steps(maze, start, horizon, closed=closed):
            if cell == goal_cell:
                continue
            if not self._position_has_route_block(maze, cell, goal_cell, closed=closed):
                return False
        return True

    def _cell_preserves_route_blocks(self, cell):
        start = self._cell_tuple(self.current_pos)
        return self._map_supports_route_blocks(
            self.maze, self.goal_pos, start=start, closed=cell
        )

    def _goal_allows_route_block_from(self, maze, start, goal, closed=None):
        start_cell = self._cell_tuple(start)
        goal_cell = self._cell_tuple(goal)
        path = self._maze_path(maze, start_cell, goal_cell, closed=closed)
        if path is None or len(path) < 3:
            return False
        closed_cells = self._as_closed(closed)
        for cell in self._maze_route_candidates(maze, start_cell, goal_cell, closed=closed):
            probe_closed = frozenset((cell,)) if closed_cells is None else closed_cells | {cell}
            if self._maze_reaches(maze, start_cell, goal_cell, closed=probe_closed):
                return True
        return False

    def _position_has_goal_change(self, maze, start, goal, closed=None):
        start_cell = self._cell_tuple(start)
        goal_cell = self._cell_tuple(goal)
        for cell in self._reachable_open_cells_on(maze, start_cell, closed=closed):
            if cell == start_cell or cell == goal_cell:
                continue
            distance = abs(cell[0] - start_cell[0]) + abs(cell[1] - start_cell[1])
            if distance < self.goal_change_min_distance:
                continue
            if self._goal_allows_route_block_from(maze, start_cell, cell, closed=closed):
                return True
        return False

    def _map_supports_goal_change(self, maze, start, goal, closed=None):
        for cell in self._cells_within_steps(
            maze, start, self._event_horizon(), closed=closed
        ):
            if not self._position_has_goal_change(maze, cell, goal, closed=closed):
                return False
        return True

    def _cell_preserves_goal_change(self, cell):
        if self.task not in HARD_MIXED_TASKS:
            return True
        start = self._cell_tuple(self.current_pos)
        return self._map_supports_goal_change(
            self.maze, start, self.goal_pos, closed=cell
        )

    def _required_simultaneous_blocks(self):
        if self.task != "overlapping_temporary":
            return self.blocks_per_event
        if len(self.event_steps) < 2:
            return 1
        interval = min(
            self.event_steps[index + 1] - self.event_steps[index]
            for index in range(len(self.event_steps) - 1)
        )
        return max(1, (self.temporary_block_duration + interval - 1) // interval)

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
        if self.task in HARD_TEMPORARY_TASKS:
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
            raise RuntimeError(f"Hard-check event already applied at step {self._steps}")

        if self.task in HARD_MIXED_TASKS:
            self._move_goal_for_mixed_event()
            self.update_environment()
        elif self.task in HARD_BLOCK_TASKS:
            if tuple(int(x) for x in self.current_pos) == tuple(
                int(x) for x in self.goal_pos
            ):
                self.applied_event_steps.add(self._steps)
                return
            self.update_environment()
        else:
            raise RuntimeError(f"Unsupported hard-check task: {self.task}")
        self.applied_event_steps.add(self._steps)

    def _cell_tuple(self, cell):
        if type(cell) is tuple and type(cell[0]) is int and type(cell[1]) is int:
            return cell
        return (int(cell[0]), int(cell[1]))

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
        return self._maze_reaches(self.maze, self.current_pos, self.goal_pos, closed=cell)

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
            for cell in path:
                if cell != current_cell and cell != goal_cell and cell not in seen:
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
                and self._cell_preserves_route_blocks(cell)
                and self._cell_preserves_goal_change(cell)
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
        """Close several aisle cells at one scheduled event step."""
        if self.task not in HARD_BLOCK_TASKS:
            raise RuntimeError(f"Unsupported hard-check task: {self.task}")
        if self._steps not in self.event_steps:
            raise RuntimeError("Hard-check block must fire at a scheduled event step")

        self.maze_before_event = np.array(self.maze, copy=True)
        blocked_before = list(self.blocked_cells)
        obstacles_before = set(self.obstacle_positions)
        temporary_before = [dict(item) for item in self.temporary_blocks]
        blocked_now = []
        try:
            for _ in range(self.blocks_per_event):
                blocked_cell = self._select_block_cell()
                if blocked_cell in blocked_now:
                    raise RuntimeError("Hard-check event selected the same cell twice")
                if self.maze[blocked_cell] == 1:
                    raise RuntimeError("Hard-check block target must be an open aisle cell")
                self.maze[blocked_cell] = 1
                self.blocked_cells.append(blocked_cell)
                self.obstacle_positions.add(blocked_cell)
                blocked_now.append(blocked_cell)
                if self.task in HARD_TEMPORARY_TASKS:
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
        except Exception:
            self.maze = np.array(self.maze_before_event, copy=True)
            self.blocked_cells = blocked_before
            self.obstacle_positions = obstacles_before
            self.temporary_blocks = temporary_before
            raise

        if len(blocked_now) != self.blocks_per_event:
            raise RuntimeError("Hard-check event must close the frozen number of cells")
        if self.task in HARD_MIXED_TASKS and not self._position_has_goal_change(
            self.maze, self.current_pos, self.goal_pos
        ):
            raise RuntimeError(
                "Hard-check mixed event must leave a reachable goal-change candidate"
            )

        self.episode_data["environment_updates"] += 1
        self.episode_data["obstacle_changes"] += len(blocked_now)
        self.last_change_step = self._steps
        self.change_steps.append(self._steps)
        self.last_blocked_cells = tuple(blocked_now)

    def _reopen_temporary_block(self, item):
        """Reopen one temporary blockage after its duration."""
        if self.task not in HARD_TEMPORARY_TASKS:
            raise RuntimeError("Only overlapping_temporary can reopen a blocked cell")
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

    def _reachable_open_cells(self):
        start = self._cell_tuple(self.current_pos)
        visited = {start}
        queue = [start]
        head = 0
        while head < len(queue):
            row, col = queue[head]
            head += 1
            for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                neighbor = (row + delta_row, col + delta_col)
                if neighbor in visited or not self._on_map(neighbor):
                    continue
                if self.maze[neighbor] == 1:
                    continue
                visited.add(neighbor)
                queue.append(neighbor)
        return visited

    def _goal_allows_route_block(self, goal):
        current_cell = self._cell_tuple(self.current_pos)
        goal_cell = self._cell_tuple(goal)
        path = self._open_path(goal_cell)
        if path is None or len(path) < 3:
            return False
        candidates = []
        seen = set()
        for cell in path[1:-1]:
            cell = self._cell_tuple(cell)
            if cell not in seen:
                candidates.append(cell)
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
                    candidates.append(neighbor)
                    seen.add(neighbor)
        for cell in candidates:
            if cell == current_cell or cell == goal_cell:
                continue
            if self.maze[cell] == 1:
                continue
            if self._path_exists_avoiding(goal_cell, cell):
                return True
        return False

    def _open_path(self, goal):
        start = self._cell_tuple(self.current_pos)
        goal = self._cell_tuple(goal)
        if start == goal:
            return [start]
        parent = {start: None}
        queue = [start]
        head = 0
        found = False
        while head < len(queue):
            row, col = queue[head]
            head += 1
            for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                neighbor = (row + delta_row, col + delta_col)
                if neighbor in parent or not self._on_map(neighbor):
                    continue
                if self.maze[neighbor] == 1:
                    continue
                parent[neighbor] = (row, col)
                if neighbor == goal:
                    found = True
                    break
                queue.append(neighbor)
            if found:
                break
        if not found:
            return None
        path = [goal]
        while path[-1] != start:
            path.append(parent[path[-1]])
        path.reverse()
        return path

    def _path_exists_avoiding(self, goal, blocked_cell):
        start = self._cell_tuple(self.current_pos)
        goal = self._cell_tuple(goal)
        blocked_cell = self._cell_tuple(blocked_cell)
        if start == blocked_cell or goal == blocked_cell:
            return False
        if start == goal:
            return True
        visited = {start}
        queue = [start]
        head = 0
        while head < len(queue):
            row, col = queue[head]
            head += 1
            for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                neighbor = (row + delta_row, col + delta_col)
                if neighbor in visited or neighbor == blocked_cell:
                    continue
                if not self._on_map(neighbor) or self.maze[neighbor] == 1:
                    continue
                if neighbor == goal:
                    return True
                visited.add(neighbor)
                queue.append(neighbor)
        return False

    def _select_new_goal(self):
        current_cell = self._cell_tuple(self.current_pos)
        current_goal = self._cell_tuple(self.goal_pos)
        reachable = self._reachable_open_cells()
        candidates = []
        for row in range(self.height):
            for col in range(self.width):
                candidate = (row, col)
                if candidate == current_cell or candidate == current_goal:
                    continue
                if candidate not in reachable:
                    continue
                distance = abs(candidate[0] - current_cell[0]) + abs(
                    candidate[1] - current_cell[1]
                )
                if (
                    distance >= self.goal_change_min_distance
                    and self._goal_allows_route_block(candidate)
                ):
                    candidates.append(candidate)
        if not candidates:
            raise RuntimeError("Hard-check goal change found no valid pickup candidate")
        index = int(self.np_random.integers(0, len(candidates)))
        return candidates[index]

    def _move_goal_for_mixed_event(self):
        """Move the goal first so the following block keeps a path to the new goal."""
        if self.task not in HARD_MIXED_TASKS:
            raise RuntimeError("Only block_and_goal_change can move the goal")
        if self._steps not in self.event_steps:
            raise RuntimeError("Mixed goal change must fire at a scheduled event step")

        maze_before_goal = np.array(self.maze, copy=True)
        self.previous_goal = self._cell_tuple(self.goal_pos)
        new_goal = self._select_new_goal()
        if new_goal == self.previous_goal:
            raise RuntimeError("Mixed goal change must choose a different goal")
        self.goal_pos = np.array(new_goal, dtype=np.int32)
        self.goal_changed = True

        if not np.array_equal(self.maze, maze_before_goal):
            raise RuntimeError("Mixed goal change must leave the shelf map unchanged")
        self._ensure_path_exists()
        self._ensure_agent_not_trapped()
        self.episode_data["goal_changes"] += 1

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
