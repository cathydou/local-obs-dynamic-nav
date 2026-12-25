import numpy as np
import gymnasium as gym
from gymnasium import spaces
import logging

from benchmark_config import (
    LEVEL5_BLOCK_RULE,
    LEVEL5_EVENT_STEP,
    LEVEL5_GOAL_CANDIDATES,
    LEVEL5_GOAL_CHANGE_RULE,
    LEVEL5_INITIAL_GOAL,
    LEVEL5_MAX_STEPS,
    LEVEL5_OBSERVATION,
    LEVEL5_OBSERVATION_RANGE,
    LEVEL5_PROTOCOL_FROZEN,
    LEVEL5_REOPEN_STEP,
    LEVEL5_SHELF_AISLE_MAP,
    LEVEL5_SIZE,
    LEVEL5_START,
    LEVEL5_TASKS,
    LEVEL5_TEMPORARY_BLOCK_DURATION,
    LEVEL5_VISIBLE_CELL_STATES,
    LEVEL5_VISIBLE_DIRECTIONS,
)

LEVEL5_BLOCK_TASKS = ("permanent_block", "temporary_block")
LEVEL5_DIRECTION_ACTIONS = {
    "up": 0,
    "down": 1,
    "left": 2,
    "right": 3,
}


class Level5ShelfAisleEnv(gym.Env):
    """Fixed shelf-and-aisle environment for the Level-5 protocol.

    The evaluator may still read the true map to place events. Each
    reset and step returns only the current position and the four
    adjacent cells.
    """
    
    # 定义动作空间
    ACTIONS = {
        0: np.array([-1, 0]),  # 上
        1: np.array([1, 0]),   # 下
        2: np.array([0, -1]),  # 左
        3: np.array([0, 1])    # 右
    }
    
    def __init__(self, size=LEVEL5_SIZE, seed=None, task="permanent_block"):
        super().__init__()
        
        # 环境参数
        self.size = size
        if self.size != LEVEL5_SIZE:
            raise ValueError(f"Level-5 shelf map size must be {LEVEL5_SIZE}")
        if task not in LEVEL5_TASKS:
            raise ValueError(f"Unsupported Level-5 task: {task}")
        if LEVEL5_BLOCK_RULE != "first_shortest_path_cell_ahead":
            raise ValueError(f"Unsupported Level-5 block rule: {LEVEL5_BLOCK_RULE}")
        if LEVEL5_GOAL_CHANGE_RULE != "first_candidate_not_current_goal_or_position":
            raise ValueError(f"Unsupported Level-5 goal-change rule: {LEVEL5_GOAL_CHANGE_RULE}")
        if not LEVEL5_PROTOCOL_FROZEN:
            raise RuntimeError("Level-5 protocol must be frozen before use")
        if LEVEL5_OBSERVATION != "position_and_adjacent_four":
            raise ValueError(f"Unsupported Level-5 observation: {LEVEL5_OBSERVATION}")
        if LEVEL5_OBSERVATION_RANGE != 1:
            raise ValueError("Level-5 observation range must be 1")
        if LEVEL5_VISIBLE_DIRECTIONS != ("up", "down", "left", "right"):
            raise ValueError("Level-5 visible directions must be the four adjacent cells")
        if LEVEL5_VISIBLE_CELL_STATES != ("free", "blocked", "off_map"):
            raise ValueError("Level-5 visible cell states must be free, blocked, or off_map")
        if LEVEL5_REOPEN_STEP != LEVEL5_EVENT_STEP + LEVEL5_TEMPORARY_BLOCK_DURATION:
            raise RuntimeError("Level-5 reopen step must equal event step plus duration")
        self.task = task
        self.max_steps = LEVEL5_MAX_STEPS
        
        # 动作和观察空间
        self.action_space = gym.spaces.Discrete(4)  # 上下左右四个动作
        self.observation_space = gym.spaces.Dict(
            {
                "position": gym.spaces.Box(
                    low=0, high=size - 1, shape=(2,), dtype=np.int32
                ),
                "adjacent": gym.spaces.Dict(
                    {
                        direction: gym.spaces.Text(max_length=7)
                        for direction in LEVEL5_VISIBLE_DIRECTIONS
                    }
                ),
            }
        )
        
        # 奖励设置 - 移到这里
        self.STEP_PENALTY = -0.1
        self.COLLISION_PENALTY = -1.0
        self.GOAL_REWARD = 10.0
        
        # 初始化随机数生成器
        self.np_random = np.random.default_rng(seed)
        
        # 位置相关
        self.current_pos = None
        self.previous_pos = None
        self.goal_pos = None
        self.obstacle_positions = set()
        
        # 环境动态变化相关
        self._steps = 0
        self.last_change_step = 0
        self.change_steps = []
        self.blocked_cell = None
        self.maze_before_event = None
        self.reopen_step = None
        self.reopened = False
        self.previous_goal = None
        self.goal_changed = False
        
        # 记录每个episode的数据
        self.episode_data = {
            'environment_updates': 0,  # 环境更新次数
            'goal_changes': 0,         # 目标位置变化次数
            'obstacle_changes': 0,     # 障碍物变化次数
            'path_length': 0           # 最优路径长度
        }
        
        # 初始化环境
        self.reset(seed=seed)
        
        # 迷宫相关属性
        self.maze = np.array(LEVEL5_SHELF_AISLE_MAP, dtype=np.int32)
        
    def seed(self, seed=None):
        """设置随机种子"""
        if seed is not None:
            np.random.seed(seed)
        return [seed]
        
    def reset(self, seed=None, options=None):
        """重置环境"""
        super().reset(seed=seed)
        
        # 使用冻结的固定货架通道图
        self.maze = self.generate_maze()
        self.obstacle_positions = {
            (row, col)
            for row in range(self.size)
            for col in range(self.size)
            if self.maze[row, col] == 1
        }

        self.current_pos = np.array(LEVEL5_START, dtype=np.int32)
        self.goal_pos = np.array(LEVEL5_INITIAL_GOAL, dtype=np.int32)
        if self.maze[tuple(self.current_pos)] == 1:
            raise RuntimeError("Level-5 start must sit on an aisle cell")
        if self.maze[tuple(self.goal_pos)] == 1:
            raise RuntimeError("Level-5 goal must sit on an aisle cell")

        path_exists, _ = self.bfs(self.current_pos, self.goal_pos, self.maze)
        if not path_exists:
            raise RuntimeError("Level-5 shelf map must keep a path from start to goal")
        if not self._agent_has_valid_move():
            raise RuntimeError("Level-5 start must not be trapped")
        
        # 重置步数和位置记录
        self._steps = 0
        self.previous_pos = self.current_pos.copy()
        self.last_change_step = 0
        self.change_steps = []
        self.blocked_cell = None
        self.maze_before_event = None
        self.reopen_step = None
        self.reopened = False
        self.previous_goal = None
        self.goal_changed = False
        self.episode_data = {
            'environment_updates': 0,
            'goal_changes': 0,
            'obstacle_changes': 0,
            'path_length': 0
        }
        
        return self.local_observation(), {}
        
    def step(self, action):
        """执行一步动作"""
        self._steps += 1
        
        # 获取动作对应的方向
        direction = self.ACTIONS[action]
        next_pos = self.current_pos + direction
        
        # 检查是否超出边界
        if (next_pos < 0).any() or (next_pos >= self.size).any():
            self._apply_scheduled_event()
            return self.local_observation(), self.COLLISION_PENALTY, False, {}, self._step_info()
        
        # 检查是否撞墙
        if self.maze[tuple(next_pos)] == 1:
            self._apply_scheduled_event()
            return self.local_observation(), self.COLLISION_PENALTY, False, {}, self._step_info()
        
        # 更新位置
        self.current_pos = next_pos
        
        # 检查是否到达目标
        reached_goal = np.array_equal(self.current_pos, self.goal_pos)
        if reached_goal and self._steps < LEVEL5_EVENT_STEP:
            raise RuntimeError("Level-5 agent reached the goal before the scheduled event")
        done = reached_goal or self._steps >= self.max_steps
        
        # 计算到目标的距离
        old_distance = np.sum(np.abs(self.previous_pos - self.goal_pos))
        new_distance = np.sum(np.abs(self.current_pos - self.goal_pos))
        
        # 奖励结构
        if reached_goal:
            reward = self.GOAL_REWARD
        elif self.maze[tuple(next_pos)] == 1:  # 撞墙
            reward = self.COLLISION_PENALTY
        else:
            # 根据是否接近目标给予奖励
            reward = self.STEP_PENALTY + (old_distance - new_distance)

        self._apply_scheduled_event()
        
        self.previous_pos = self.current_pos.copy()
        
        return self.local_observation(), reward, done, {}, self._step_info()
        
    def generate_maze(self):
        """Load the frozen Level-5 shelf-and-aisle map."""
        maze = np.array(LEVEL5_SHELF_AISLE_MAP, dtype=np.int32)
        if maze.shape != (self.size, self.size):
            raise ValueError("Frozen Level-5 shelf map does not match LEVEL5_SIZE")
        return maze
    
    def find_empty_position(self):
        """找到一个合适的空位置"""
        while True:
            pos = np.array([
                self.np_random.integers(0, self.size),
                self.np_random.integers(0, self.size)
            ])
            if self.maze[tuple(pos)] == 0:  # 确保位置是空的
                return pos
    
    def _step_info(self):
        return {
            "goal_pos": self._cell_tuple(self.goal_pos),
            "goal_changed": self.goal_changed and self.last_change_step == self._steps,
        }

    def local_observation(self):
        """Return position and the four adjacent cells. Do not include the maze."""
        adjacent = {}
        for direction in LEVEL5_VISIBLE_DIRECTIONS:
            adjacent[direction] = self._adjacent_cell_state(direction)
        return {
            "position": np.array(self.current_pos, copy=True),
            "adjacent": adjacent,
        }

    def _adjacent_cell_state(self, direction):
        action = LEVEL5_DIRECTION_ACTIONS[direction]
        next_pos = self.current_pos + self.ACTIONS[action]
        if (next_pos < 0).any() or (next_pos >= self.size).any():
            return "off_map"
        if self.maze[tuple(next_pos)] == 1:
            return "blocked"
        return "free"

    def _apply_scheduled_event(self):
        if self.task in LEVEL5_BLOCK_TASKS and self._steps == LEVEL5_EVENT_STEP:
            self.update_environment()
        elif self.task == "goal_change" and self._steps == LEVEL5_EVENT_STEP:
            self._apply_goal_change()
        elif (
            self.task == "temporary_block"
            and self._steps == LEVEL5_REOPEN_STEP
        ):
            self._reopen_temporary_block()

    def _cell_tuple(self, cell):
        return tuple(int(x) for x in cell)

    def _shortest_path(self):
        path_exists, path = self.bfs(self.current_pos, self.goal_pos, self.maze)
        if not path_exists:
            raise RuntimeError("Level-5 shelf map lost the path from agent to goal")
        return [self._cell_tuple(cell) for cell in path]

    def _select_block_cell(self):
        path = self._shortest_path()
        if len(path) < 2:
            raise RuntimeError("Level-5 block needs a path cell ahead of the agent")

        blocked_cell = path[1]
        current_cell = self._cell_tuple(self.current_pos)
        goal_cell = self._cell_tuple(self.goal_pos)
        if blocked_cell == current_cell or blocked_cell == goal_cell:
            raise RuntimeError("Level-5 block cannot close the current cell or the goal")
        if self.maze[blocked_cell] == 1:
            raise RuntimeError("Level-5 block target must be an open aisle cell")

        probe = np.array(self.maze, copy=True)
        probe[blocked_cell] = 1
        path_exists, _ = self.bfs(self.current_pos, self.goal_pos, probe)
        if not path_exists:
            raise RuntimeError("Level-5 block must leave an alternate path to the goal")
        return blocked_cell

    def update_environment(self):
        """Close the current corridor ahead at the frozen event step."""
        if self.task not in LEVEL5_BLOCK_TASKS:
            raise RuntimeError(f"Unsupported Level-5 task: {self.task}")
        if self._steps != LEVEL5_EVENT_STEP:
            raise RuntimeError("Level-5 block must fire at the frozen event step")
        if self.blocked_cell is not None:
            raise RuntimeError("Level-5 block already applied in this episode")

        self.maze_before_event = np.array(self.maze, copy=True)
        blocked_cell = self._select_block_cell()
        self.maze[blocked_cell] = 1
        self.blocked_cell = blocked_cell
        self.obstacle_positions.add(blocked_cell)

        self._ensure_path_exists()
        self._ensure_agent_not_trapped()

        self.episode_data['environment_updates'] += 1
        self.episode_data['obstacle_changes'] += 1
        self.last_change_step = self._steps
        self.change_steps.append(self._steps)

    def _reopen_temporary_block(self):
        """Reopen the temporary blockage after the frozen duration."""
        if self.task != "temporary_block":
            raise RuntimeError("Only temporary_block can reopen a blocked cell")
        if self._steps != LEVEL5_REOPEN_STEP:
            raise RuntimeError("Temporary block must reopen at the frozen reopen step")
        if self.blocked_cell is None:
            raise RuntimeError("Temporary block cannot reopen before the corridor is closed")
        if self.reopened:
            raise RuntimeError("Temporary block already reopened in this episode")
        if self.maze[self.blocked_cell] != 1:
            raise RuntimeError("Temporary block cell must stay closed until reopen")

        self.maze[self.blocked_cell] = 0
        self.obstacle_positions.discard(self.blocked_cell)
        self.reopened = True
        self.reopen_step = self._steps

        self._ensure_path_exists()
        self._ensure_agent_not_trapped()

        self.episode_data['environment_updates'] += 1
        self.episode_data['obstacle_changes'] += 1
        self.last_change_step = self._steps
        self.change_steps.append(self._steps)

    def _select_new_goal(self):
        current_cell = self._cell_tuple(self.current_pos)
        current_goal = self._cell_tuple(self.goal_pos)
        for candidate in LEVEL5_GOAL_CANDIDATES:
            if candidate != current_goal and candidate != current_cell:
                if self.maze[candidate] == 1:
                    raise RuntimeError("Level-5 goal candidate must sit on an aisle cell")
                path_exists, _ = self.bfs(self.current_pos, np.array(candidate), self.maze)
                if not path_exists:
                    raise RuntimeError("Level-5 goal change must keep a path to the new goal")
                return candidate
        raise RuntimeError("Level-5 goal change found no valid pickup candidate")

    def _apply_goal_change(self):
        """Move the pickup goal and keep the shelf map unchanged."""
        if self.task != "goal_change":
            raise RuntimeError("Only goal_change can move the pickup goal")
        if self._steps != LEVEL5_EVENT_STEP:
            raise RuntimeError("Goal change must fire at the frozen Level-5 event step")
        if self.goal_changed:
            raise RuntimeError("Goal change already applied in this episode")

        self.maze_before_event = np.array(self.maze, copy=True)
        self.previous_goal = self._cell_tuple(self.goal_pos)
        new_goal = self._select_new_goal()
        self.goal_pos = np.array(new_goal, dtype=np.int32)
        self.goal_changed = True

        if not np.array_equal(self.maze, self.maze_before_event):
            raise RuntimeError("Goal change must leave the shelf map unchanged")
        self._ensure_path_exists()
        self._ensure_agent_not_trapped()

        self.episode_data['environment_updates'] += 1
        self.episode_data['goal_changes'] += 1
        self.last_change_step = self._steps
        self.change_steps.append(self._steps)
        
    def _set_goal(self):
        """设置目标位置"""
        while True:
            x = self.np_random.integers(0, self.size)
            y = self.np_random.integers(0, self.size)
            candidate_pos = np.array([x, y])
            
            # 使用 np.array_equal 进行数组比较
            if (not np.array_equal(candidate_pos, self.current_pos) and 
                self.maze[x, y] == 0):  # 确保目标不在障碍物上
                self.goal_pos = candidate_pos
                break
                
    def _calculate_reward(self, new_pos, hit_obstacle):
        """计算奖励"""
        if hit_obstacle:
            return self.reward_scale['obstacle']
            
        if new_pos == self.goal_pos:
            return self.reward_scale['goal']
            
        # 计算与目标的曼哈顿距离变化
        old_dist = abs(self.current_pos[0] - self.goal_pos[0]) + abs(self.current_pos[1] - self.goal_pos[1])
        new_dist = abs(new_pos[0] - self.goal_pos[0]) + abs(new_pos[1] - self.goal_pos[1])
        
        if new_dist < old_dist:
            return self.reward_scale['approach']
        elif new_dist > old_dist:
            return self.reward_scale['away']
        return 0
        
    def bfs(self, start, goal, maze):
        """广度优先搜索寻找路径"""
        if np.array_equal(start, goal):
            return True, [start]
        
        visited = set()
        queue = [(start, [start])]
        visited.add(tuple(start))
        
        while queue:
            current, path = queue.pop(0)
            
            for action in self.ACTIONS.values():
                next_pos = current + action
                next_pos_tuple = tuple(next_pos)
                
                # 检查是否有效
                if (next_pos < 0).any() or (next_pos >= self.size).any():
                    continue
                if maze[tuple(next_pos)] == 1:  # 是障碍物
                    continue
                if next_pos_tuple in visited:
                    continue
                
                # 检查是否到达目标
                if np.array_equal(next_pos, goal):
                    return True, path + [next_pos]
                
                # 添加到队列
                visited.add(next_pos_tuple)
                queue.append((next_pos, path + [next_pos]))
        
        return False, []

    def _ensure_path_exists(self):
        """Keep the frozen shelves intact; missing paths are protocol errors."""
        path_exists, _ = self.bfs(self.current_pos, self.goal_pos, self.maze)
        if not path_exists:
            raise RuntimeError("Level-5 shelf map lost the path from agent to goal")

    def get_optimal_path_length(self):
        """获取最短路径长度"""
        from queue import Queue
        
        if np.array_equal(self.current_pos, self.goal_pos):
            return 0
            
        visited = set()
        q = Queue()
        q.put((tuple(self.current_pos), 0))
        visited.add(tuple(self.current_pos))
        
        while not q.empty():
            pos, dist = q.get()
            
            for action in self.ACTIONS.values():
                next_pos = tuple(np.array(pos) + action)
                
                if (next_pos[0] < 0 or next_pos[0] >= self.size or
                    next_pos[1] < 0 or next_pos[1] >= self.size or
                    self.maze[next_pos] == 1 or
                    next_pos in visited):
                    continue
                
                if np.array_equal(next_pos, tuple(self.goal_pos)):
                    return dist + 1
                
                visited.add(next_pos)
                q.put((next_pos, dist + 1))
        
        return float('inf')  # 如果没有路径

    def get_current_metrics(self):
        """返回当前环境的指标"""
        return {
            'goal_changes': self.episode_data['goal_changes'],
            'obstacle_changes': self.episode_data['obstacle_changes'],
            'path_length': self.get_optimal_path_length(),
            'environment_stability': 1.0 / (1.0 + self.episode_data['environment_updates']),
            'current_distance': (abs(self.current_pos[0] - self.goal_pos[0]) + 
                               abs(self.current_pos[1] - self.goal_pos[1])),
            'obstacle_density': len(self.obstacle_positions) / (self.size * self.size),
            'map_kind': 'shelf_aisle',
            'steps_since_last_change': self._steps - self.last_change_step
        }

    def _agent_has_valid_move(self):
        for action in self.ACTIONS.values():
            next_pos = self.current_pos + action
            if ((next_pos >= 0).all() and (next_pos < self.size).all() and
                    self.maze[tuple(next_pos)] == 0):
                return True
        return False

    def _ensure_agent_not_trapped(self):
        """Keep the frozen shelves intact; a trapped start is a protocol error."""
        if not self._agent_has_valid_move():
            raise RuntimeError("Level-5 agent is trapped on the shelf map")