import numpy as np
from collections import defaultdict, deque
import random

from benchmark_config import LEVEL3_REPLAN_TRIGGERS, LEVEL3_SIZE
from occupancy_map import ACTION_DELTA, BLOCKED, FREE, OPPOSITE_ACTION, UNKNOWN, OccupancyMap
from occupancy_planner import next_planned_action, plan_on_occupancy, planned_edge_is_valid

class OccupancyPlanAgent:
    def __init__(
        self,
        action_space,
        height,
        width,
        use_goal_bias=True,
        use_wall_memory=True,
        use_change_detection=True,
        use_dual_memory=True,
    ):
        self.action_space = action_space
        self.use_goal_bias = use_goal_bias
        self.use_wall_memory = use_wall_memory
        self.use_change_detection = use_change_detection
        self.use_dual_memory = use_dual_memory
        self.q_table_short_term = {}  # 短期记忆（对最近环境敏感）
        self.q_table_long_term = {}   # 长期记忆（保存通用策略）
        self.memory_balance = 0.5     # 短期和长期记忆的平衡因子 (0-1)
        self.default_q_values = np.zeros(action_space.n)
        
        # 改为列表而非deque，以支持优先级经验回放
        self.experience_buffer = []  
        self.experience_priorities = []  # 存储经验的优先级
        self.max_buffer_size = 1000
        
        # 学习参数：与官方 Q-learning 对照使用同一套核心超参
        self.epsilon = 0.9
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.995
        self.alpha = 0.5
        self.gamma = 0.9
        
        # 反思机制参数
        self.confidence_threshold = 0.25
        self.adaptation_threshold = 0.35  # 已调整为0.35
        self.recent_confidences = deque(maxlen=10)
        self.recent_rewards = deque(maxlen=10)
        self.recent_steps = deque(maxlen=10)
        self.reflection_memory = []
        self.reflection_frequency = 5
        
        # 访问统计
        self.visit_counts = defaultdict(int)
        self.np_random = np.random.default_rng()
        
        # 目标位置
        self.goal_pos = None
        
        # 墙壁记忆
        self.wall_memory = {}
        self.wall_memory_age = {}  # 记录墙壁记忆的年龄
        self.memory_refresh_freq = 20  # 每20步检查一次墙壁记忆
        self.blocked_recheck_age = 18  # blocked 记忆超过一次变化周期后需要复查
        self.steps_count = 0  # 步数计数器
        self.last_conflict_cells = set()
        self.last_locked_edge = None
        self.post_change_steps_left = 0
        self.post_change_explore_horizon = 18
        self.last_occupancy_update = {"conflict": False, "updated": []}
        self.closed_passages = set()
        self.reopen_candidates = {}
        self.visited_cells = set()
        self.last_move_action = None
        self.reopen_probe_limit = 2
        self.reopen_confirm_age = 24
        self.planning_height = int(height)
        self.planning_width = int(width)
        if self.planning_height != LEVEL3_SIZE or self.planning_width != LEVEL3_SIZE:
            raise ValueError(
                f"Level-3 occupancy planner map bounds must be {LEVEL3_SIZE}x{LEVEL3_SIZE}"
            )
        self.planning_size = LEVEL3_SIZE
        self.current_plan = None
        self.replan_count = 0
        self.last_replan_step = None
        self.last_replan_triggers = ()
        self.pending_replan_triggers = set()
        self.last_state = None

        # 局部占用图：每个格子、每个方向记录 unknown / free / blocked
        self.occupancy_map = OccupancyMap(
            action_space.n, self.planning_height, self.planning_width
        )
        
        # 环境变化检测
        self.state_action_results = {}  # 记录状态-动作对的结果历史
        self.environment_stability = 1.0  # 环境稳定性估计 (1.0表示完全稳定)
        self.env_change_detected = False  # 是否检测到环境变化
        self.last_env_change_step = 0  # 上次检测到环境变化的步数
        
        # 环境变化检测参数调整
        self.environment_stability_threshold = 0.6  # 从0.5恢复到0.6
        self.env_change_cooldown = 30  # 从40降低到30
        
        # 知识转移参数
        self.knowledge_transfer_interval = 100  # 每100步执行一次知识转移
        self.last_knowledge_transfer_step = 0  # 上次知识转移的步数
    
    def select_action(self, state):
        """改进的动作选择策略 - 更平衡的版本"""
        state_key = tuple(state)
        self.last_state = tuple(int(x) for x in state)
        self.visit_counts[state_key] += 1
        self.visited_cells.add(tuple(int(x) for x in state))
        
        # 更新 epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        # 构建候选动作：默认朝目标走；关掉方向引导后改为全部动作
        if self.use_goal_bias:
            current_pos = np.array(state)
            goal_direction = self.goal_pos - current_pos
            vertical_dist = abs(goal_direction[0])
            horizontal_dist = abs(goal_direction[1])

            possible_actions = []
            if vertical_dist >= horizontal_dist:
                if goal_direction[0] > 0:
                    possible_actions.append(1)  # 下
                else:
                    possible_actions.append(0)  # 上

            if horizontal_dist >= vertical_dist:
                if goal_direction[1] > 0:
                    possible_actions.append(3)  # 右
                else:
                    possible_actions.append(2)  # 左
        else:
            possible_actions = list(range(self.action_space.n))

        # 刚确认堵住的方向不再当作可走；只有待复查时才允许再试一次
        if self.use_wall_memory:
            self._mark_stale_closed_passages()
            recheck_actions = self._closed_passage_recheck_actions(state)
            if recheck_actions:
                action = self._select_recheck_action(state, possible_actions, recheck_actions)
                self._consume_post_change_explore_step()
                return action

            probe_action = self._probe_action_toward_reopen_candidate(state)
            if probe_action is not None:
                self._consume_post_change_explore_step()
                return probe_action

            reopen_action = self._step_toward_closed_passage_recheck(state)
            if reopen_action is not None:
                self._consume_post_change_explore_step()
                return reopen_action

        # 占用图上有路时，按规划的下一步走；没有路时才退回 Q 值和探索
        planned_action = self._next_occupancy_plan_action(state)
        if planned_action is not None:
            self._consume_post_change_explore_step()
            return planned_action

        if self.use_wall_memory:
            possible_actions = [
                action for action in possible_actions
                if not self._is_locked_blocked(state, action)
            ]

        # 如果所有预期动作都不可行，改走尚未锁死的方向
        if not possible_actions:
            action = self._select_unlocked_action(state)
            self._consume_post_change_explore_step()
            return action

        # 变化后提高探索，并偏向未知方向
        if self.post_change_steps_left > 0 and self.np_random.random() < self.epsilon:
            unknown_actions = self._unknown_open_actions(state)
            if unknown_actions:
                goal_unknown = [
                    action for action in unknown_actions
                    if action in possible_actions
                ]
                self._consume_post_change_explore_step()
                return int(self.np_random.choice(goal_unknown or unknown_actions))

        # epsilon-greedy with direction bias
        if self.np_random.random() < self.epsilon:
            self._consume_post_change_explore_step()
            if possible_actions and self.np_random.random() < 0.7:
                return int(self.np_random.choice(possible_actions))
            return self._select_unlocked_action(state)

        # 使用短期和长期记忆的组合来选择动作
        if state_key not in self.q_table_short_term:
            self.q_table_short_term[state_key] = self.default_q_values.copy()
        if self.use_dual_memory and state_key not in self.q_table_long_term:
            self.q_table_long_term[state_key] = self.default_q_values.copy()

        if self.use_dual_memory:
            # 平滑记忆平衡调整
            target_balance = max(0.3, min(0.7, 1.0 - self.environment_stability))
            self.memory_balance = 0.9 * self.memory_balance + 0.1 * target_balance  # 平滑调整

            # 组合两种记忆的Q值
            combined_q_values = (
                self.memory_balance * self.q_table_short_term[state_key] +
                (1 - self.memory_balance) * self.q_table_long_term[state_key]
            )
        else:
            combined_q_values = self.q_table_short_term[state_key]
        
        # 计算UCB值
        ucb_values = combined_q_values + np.sqrt(
            2 * np.log(sum(self.visit_counts.values())) / 
            (np.array([self.visit_counts[state_key]] * self.action_space.n) + 1e-6)
        )
        if self.use_wall_memory:
            for action in range(self.action_space.n):
                if self._is_locked_blocked(state, action):
                    ucb_values[action] = -np.inf
            if np.all(np.isneginf(ucb_values)):
                action = self._select_unlocked_action(state)
                self._consume_post_change_explore_step()
                return action

        self._consume_post_change_explore_step()
        return int(np.argmax(ucb_values))
    
    def learn(self, state, action, reward, next_state, done, steps):
        """学习方法 - 使用优先级经验回放"""
        # 先按真实通行结果更新记忆：碰撞立刻锁成 blocked
        self.steps_count += 1
        occupancy_update = self.occupancy_map.observe_transition(
            state, action, next_state, self.steps_count
        )
        self.last_occupancy_update = occupancy_update
        if self.use_wall_memory:
            next_cell = tuple(int(x) for x in next_state)
            if (
                tuple(int(x) for x in state) != next_cell
                and next_cell in self.reopen_candidates
            ):
                skip_edges = {
                    (tuple(int(x) for x in state), int(action)),
                    (next_cell, OPPOSITE_ACTION[int(action)]),
                }
                extra_updates = self.occupancy_map.reopen_blocked_incomings(
                    next_state, skip_edges
                )
                if extra_updates:
                    occupancy_update = {
                        "conflict": True,
                        "updated": list(occupancy_update["updated"]) + extra_updates,
                    }
                    self.last_occupancy_update = occupancy_update
            self._sync_wall_memory(occupancy_update["updated"])
            self._update_closed_passages(state, action, next_state, occupancy_update)
        if tuple(int(x) for x in state) == tuple(int(x) for x in next_state):
            self.occupancy_map.lock_blocked(state, action, self.steps_count)
            self.last_locked_edge = (tuple(int(x) for x in state), int(action))
        if occupancy_update["conflict"]:
            self.occupancy_map.mark_conflict_neighborhood_for_recheck(
                state, action, next_state
            )
            if tuple(int(x) for x in state) == tuple(int(x) for x in next_state):
                self.occupancy_map.lock_blocked(state, action, self.steps_count)
            self.last_conflict_cells = self.occupancy_map.conflict_cells(
                state, action, next_state
            )
            self._relock_fresh_closed_passages()
            self._raise_exploration_after_change()

        self.last_state = tuple(int(x) for x in next_state)
        self._collect_replan_triggers_after_learn(
            state, action, next_state, occupancy_update
        )
        self._replan_if_needed(next_state)

        # 计算当前置信度
        confidence = self.calculate_confidence(state, next_state, reward)
        self.recent_confidences.append(confidence)
        self.recent_rewards.append(reward)
        if done:
            self.recent_steps.append(steps)
        
        # 存储经验
        state_key = tuple(state)
        next_state_key = tuple(next_state)
        
        # 计算TD误差作为优先级
        if state_key not in self.q_table_short_term:
            self.q_table_short_term[state_key] = self.default_q_values.copy()
        if next_state_key not in self.q_table_short_term:
            self.q_table_short_term[next_state_key] = self.default_q_values.copy()
        
        next_max = np.max(self.q_table_short_term[next_state_key])
        target = reward + self.gamma * next_max * (1 - done)
        current = self.q_table_short_term[state_key][action]
        td_error = abs(target - current)
        
        # 检测环境变化
        state_action_key = (state_key, action)
        current_result = (next_state_key, reward)
        
        # 记录结果并检测变化
        if self.use_change_detection:
            if state_action_key in self.state_action_results:
                previous_results = self.state_action_results[state_action_key]

                # 检查结果是否一致
                consistent = True
                for prev_state, prev_reward in previous_results:
                    # 如果下一状态不同或奖励差异大，认为环境可能变化
                    if prev_state != next_state_key or abs(prev_reward - reward) > 0.5:
                        consistent = False
                        break

                if not consistent:
                    # 环境可能发生了变化
                    self.environment_stability = max(0.5, self.environment_stability * 0.8)

                    # 使用调整后的阈值
                    if (self.environment_stability < self.environment_stability_threshold and
                        (self.steps_count - self.last_env_change_step) > self.env_change_cooldown):
                        self.env_change_detected = True
                        self.last_env_change_step = self.steps_count

                        # 环境变化时的适应措施
                        self._adapt_to_environment_change()
                else:
                    # 环境稳定
                    self.environment_stability = min(1.0, self.environment_stability * 1.02)

            # 更新状态-动作结果历史 (只保留最近3个结果)
            if state_action_key not in self.state_action_results:
                self.state_action_results[state_action_key] = []

            self.state_action_results[state_action_key].append(current_result)
            if len(self.state_action_results[state_action_key]) > 3:
                self.state_action_results[state_action_key] = self.state_action_results[state_action_key][-3:]
        
        # 存储经验和优先级
        experience = (state_key, action, reward, next_state_key, done)
        
        # 如果是成功到达目标的经验，给予更高优先级
        if done and reward > 1.0:  # 成功到达目标
            priority = max(1.0, td_error) * 2.0  # 加倍优先级
        else:
            priority = max(0.01, td_error)  # 最小优先级为0.01
        
        if len(self.experience_buffer) < self.max_buffer_size:
            self.experience_buffer.append(experience)
            self.experience_priorities.append(priority)
        else:
            # 替换优先级最低的经验
            if len(self.experience_priorities) > 0:
                min_idx = np.argmin(self.experience_priorities)
                self.experience_buffer[min_idx] = experience
                self.experience_priorities[min_idx] = priority
        
        # 更新短期和长期记忆
        state_key = tuple(state)
        next_state_key = tuple(next_state)
        
        # 确保使用中的记忆都有相关状态
        memories = [self.q_table_short_term]
        if self.use_dual_memory:
            memories.append(self.q_table_long_term)
        for memory in memories:
            if state_key not in memory:
                memory[state_key] = self.default_q_values.copy()
            if next_state_key not in memory:
                memory[next_state_key] = self.default_q_values.copy()

        # 短期记忆更新 - 使用较高的学习率
        short_term_alpha = min(0.8, self.alpha * 1.5) if self.use_dual_memory else self.alpha
        old_value = self.q_table_short_term[state_key][action]
        next_max = np.max(self.q_table_short_term[next_state_key])
        new_value = (1 - short_term_alpha) * old_value + short_term_alpha * (reward + self.gamma * next_max)
        self.q_table_short_term[state_key][action] = new_value

        # 长期记忆更新 - 使用较低的学习率，更稳定
        if self.use_dual_memory:
            long_term_alpha = max(0.1, self.alpha * 0.7)
            old_value = self.q_table_long_term[state_key][action]
            next_max = np.max(self.q_table_long_term[next_state_key])
            new_value = (1 - long_term_alpha) * old_value + long_term_alpha * (reward + self.gamma * next_max)
            self.q_table_long_term[state_key][action] = new_value
        
        # 经验回放
        if len(self.experience_buffer) >= 32:
            self._learn_from_experience()

        # 过期的 blocked 记忆改为需要复查，不再靠随机删除来发现重开的路
        if self.use_wall_memory and self.steps_count % self.memory_refresh_freq == 0:
            self._refresh_wall_memory()
            self._mark_stale_closed_passages()
        
        # 调用反思机制
        self.reflect(state, action, reward, next_state, done, steps)
    
    def _learn_from_experience(self):
        """优先级经验回放"""
        if not self.experience_buffer:
            return
            
        # 计算采样概率
        priorities = np.array(self.experience_priorities)
        probs = priorities / sum(priorities)
        
        # 采样经验
        batch_size = min(32, len(self.experience_buffer))
        batch_indices = np.random.choice(
            len(self.experience_buffer), 
            batch_size, 
            replace=False,
            p=probs
        )
        
        batch = [self.experience_buffer[i] for i in batch_indices]
        
        # 学习
        for state_key, action, reward, next_state_key, done in batch:
            if state_key not in self.q_table_short_term:
                self.q_table_short_term[state_key] = self.default_q_values.copy()
            if next_state_key not in self.q_table_short_term:
                self.q_table_short_term[next_state_key] = self.default_q_values.copy()
            
            old_value = self.q_table_short_term[state_key][action]
            next_max = np.max(self.q_table_short_term[next_state_key])
            new_value = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * next_max)
            self.q_table_short_term[state_key][action] = new_value
            
            # 更新优先级
            td_error = abs(new_value - old_value)
            idx = self.experience_buffer.index((state_key, action, reward, next_state_key, done))
            self.experience_priorities[idx] = max(0.01, td_error)
    
    def calculate_confidence(self, state, next_state, reward):
        """根据碰撞结果和是否靠近已知目标估计置信度"""
        if reward <= -1.0:
            return 0.0
        if self.goal_pos is None:
            return 0.5

        old_distance = np.sum(np.abs(np.array(state) - self.goal_pos))
        new_distance = np.sum(np.abs(np.array(next_state) - self.goal_pos))
        if new_distance < old_distance:
            return 1.0
        if new_distance == old_distance:
            return 0.4
        return 0.1

    def reflect(self, state, action, reward, next_state, done, steps):
        """反思和总结经验"""
        if self.goal_pos is None:
            return
        
        try:
            # 记录反思数据
            self.reflection_memory.append((state, action, reward, next_state, done, steps))
            
            # 只有在收集了足够的数据后才进行反思
            if len(self.reflection_memory) >= self.reflection_frequency:
                # 计算性能指标
                distances = []
                progress = 0
                
                for i, (s, a, r, ns, d, _) in enumerate(self.reflection_memory):
                    if i > 0:
                        prev_s = self.reflection_memory[i-1][0]
                        prev_dist = np.sum(np.abs(np.array(prev_s) - self.goal_pos))
                        curr_dist = np.sum(np.abs(np.array(s) - self.goal_pos))
                        distances.append(curr_dist)
                        progress += (prev_dist - curr_dist)
                
                # 如果没有足够的数据计算进展，则设为0
                if not distances:
                    progress = 0
                
                # 计算性能得分 - 调整权重以更好地评估性能
                performance_score = max(
                    0.0,
                    0.5 * (progress / self.reflection_frequency) +  # 增加进展的权重
                    0.3 * (sum(1 for exp in self.reflection_memory if exp[4]) / self.reflection_frequency) +  # 完成率权重
                    0.2 * (sum(exp[2] for exp in self.reflection_memory) / self.reflection_frequency)  # 平均奖励权重
                )
                
                if performance_score < self.adaptation_threshold:
                    self.adapt_strategy(progress, distances[-1] if distances else 0)
                
                # 执行知识转移 - 只在环境相对稳定时
                if (
                    self.use_dual_memory
                    and self.environment_stability > self.environment_stability_threshold
                ):
                    self._transfer_knowledge()
                
                self.reflection_memory = []
            
        except Exception as e:
            print(f"Error in reflect: {e}")

    def set_goal_position(self, goal_pos):
        """设置目标位置"""
        new_goal = np.array(goal_pos)
        goal_changed = (
            self.goal_pos is not None
            and not np.array_equal(self.goal_pos, new_goal)
        )
        self.goal_pos = new_goal
        if goal_changed:
            self._request_replan("goal_change")
            if self.last_state is not None:
                self._replan_if_needed(self.last_state)

    def begin_episode(self):
        """新 episode 对应新地图，清空上一局的局部占用记忆。"""
        self.occupancy_map.reset()
        self.wall_memory = {}
        self.wall_memory_age = {}
        self.last_conflict_cells = set()
        self.last_locked_edge = None
        self.post_change_steps_left = 0
        self.last_occupancy_update = {"conflict": False, "updated": []}
        self.closed_passages = set()
        self.reopen_candidates = {}
        self.visited_cells = set()
        self.last_move_action = None
        self.steps_count = 0
        self.current_plan = None
        self.replan_count = 0
        self.last_replan_step = None
        self.last_replan_triggers = ()
        self.pending_replan_triggers = set()
        self.last_state = None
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

    def _is_locked_blocked(self, state, action):
        return self.occupancy_map.is_locked_blocked(state, action)

    def _unknown_open_actions(self, state):
        return [
            action for action in range(self.action_space.n)
            if self.occupancy_map.is_unknown(state, action)
            and not self._is_locked_blocked(state, action)
        ]

    def _consume_post_change_explore_step(self):
        if self.post_change_steps_left > 0:
            self.post_change_steps_left -= 1

    def _raise_exploration_after_change(self):
        self.epsilon = min(0.9, self.epsilon + 0.2)
        self.post_change_steps_left = self.post_change_explore_horizon

    def _select_unlocked_action(self, state):
        """只从当前仍可尝试的方向里选；锁死的 blocked 方向排除在外。"""
        open_actions = [
            action for action in range(self.action_space.n)
            if not self.use_wall_memory or not self._is_locked_blocked(state, action)
        ]
        if open_actions:
            if self.last_locked_edge is not None:
                locked_cell, locked_action = self.last_locked_edge
                if (
                    locked_cell == tuple(int(x) for x in state)
                    and locked_action in open_actions
                    and len(open_actions) > 1
                ):
                    open_actions = [
                        action for action in open_actions
                        if action != locked_action
                    ]
            return int(self.np_random.choice(open_actions))

        recheck_actions = self.occupancy_map.recheck_actions(state)
        if recheck_actions:
            return int(self.np_random.choice(recheck_actions))
        return int(self.action_space.sample())

    def _select_recheck_action(self, state, possible_actions, recheck_actions):
        """优先复查曾经走通过、后来被堵上的通道。"""
        state_key = tuple(int(x) for x in state)
        closed_actions = [
            action for action in recheck_actions
            if (state_key, action) in self.closed_passages
        ]
        neighborhood_actions = [
            action for action in recheck_actions
            if state_key in self.last_conflict_cells
        ]
        goal_actions = [
            action for action in recheck_actions
            if action in possible_actions
        ]
        candidates = closed_actions or neighborhood_actions or goal_actions or recheck_actions
        return int(self.np_random.choice(candidates))

    def _update_closed_passages(self, state, action, next_state, occupancy_update):
        state_key = tuple(int(x) for x in state)
        action = int(action)
        moved = state_key != tuple(int(x) for x in next_state)
        if moved:
            self.closed_passages.discard((state_key, action))

        target = self._action_target(state, action)
        next_cell = tuple(int(x) for x in next_state)
        if moved:
            self.visited_cells.add(next_cell)
            self.reopen_candidates.pop(next_cell, None)
            self.last_move_action = action
        elif self._is_on_known_map(target, state):
            self._remember_reopen_candidate(
                target,
                was_free=target in self.visited_cells,
                continued_forward=self.last_move_action == action,
            )

        if occupancy_update.get("conflict"):
            for cell, edge_action, status in occupancy_update.get("updated", []):
                edge = (tuple(cell), int(edge_action))
                if status == BLOCKED:
                    self.closed_passages.add(edge)
                    blocked_cell = self._action_target(cell, edge_action)
                    if (
                        self._is_on_known_map(blocked_cell, state)
                        and blocked_cell not in self.visited_cells
                    ):
                        self._remember_reopen_candidate(blocked_cell, was_free=True)
                elif status in (FREE, UNKNOWN):
                    self.closed_passages.discard(edge)
                    opened_cell = self._action_target(cell, edge_action)
                    if status == FREE:
                        self.reopen_candidates.pop(opened_cell, None)

    def _remember_reopen_candidate(self, cell, was_free, continued_forward=False):
        if not was_free and not continued_forward and cell not in self.reopen_candidates:
            return
        candidate = self.reopen_candidates.get(cell)
        if candidate is None:
            self.reopen_candidates[cell] = {
                "confirmed_step": self.steps_count,
                "was_free": bool(was_free),
                "probes": 0,
            }
            return
        if self.steps_count - candidate["confirmed_step"] >= self.reopen_confirm_age:
            candidate["probes"] += 1
            candidate["confirmed_step"] = self.steps_count
        candidate["was_free"] = candidate["was_free"] or bool(was_free)

    def _action_target(self, state, action):
        delta_row, delta_col = ACTION_DELTA[int(action)]
        return (int(state[0]) + delta_row, int(state[1]) + delta_col)

    def _is_on_known_map(self, cell, state):
        if cell is None:
            return False
        row_limit, col_limit = self._map_limit(state)
        return 0 <= cell[0] < row_limit and 0 <= cell[1] < col_limit

    def _mark_stale_closed_passages(self):
        pending_cells = self._pending_reopen_candidate_cells()
        for cell, action in list(self.closed_passages):
            target = self._action_target(cell, action)
            candidate = self.reopen_candidates.get(target)
            if (
                not self.occupancy_map.is_blocked(cell, action)
                or candidate is None
                or not self._candidate_ready_for_recheck(candidate)
            ):
                self.closed_passages.discard((cell, action))
                if self.occupancy_map.is_blocked(cell, action):
                    confirmed_step = self.occupancy_map.get_confirmed_step(cell, action)
                    if confirmed_step is not None:
                        self.occupancy_map.lock_blocked(cell, action, confirmed_step)
                continue
            confirmed_step = self.occupancy_map.get_confirmed_step(cell, action)
            if confirmed_step is None:
                continue
            if self.steps_count - confirmed_step >= self.reopen_confirm_age:
                self.occupancy_map.mark_recheck(cell, action)

        for blocked_cell in pending_cells:
            for action, (delta_row, delta_col) in ACTION_DELTA.items():
                neighbor = (blocked_cell[0] - delta_row, blocked_cell[1] - delta_col)
                if self.occupancy_map.is_blocked(neighbor, action):
                    self.occupancy_map.mark_recheck(neighbor, action)
                    self.closed_passages.add((neighbor, action))

    def _relock_fresh_closed_passages(self):
        for cell, action in list(self.closed_passages):
            if not self.occupancy_map.is_blocked(cell, action):
                continue
            confirmed_step = self.occupancy_map.get_confirmed_step(cell, action)
            if confirmed_step is None:
                continue
            if self.steps_count - confirmed_step < self.reopen_confirm_age:
                self.occupancy_map.lock_blocked(cell, action, confirmed_step)

    def _closed_passage_recheck_actions(self, state):
        state_key = tuple(int(x) for x in state)
        return [
            action
            for action in self.occupancy_map.recheck_actions(state)
            if (state_key, action) in self.closed_passages
        ]

    def _pending_closed_passage_cells(self):
        cells = set()
        for cell, action in self.occupancy_map.pending_recheck_edges():
            if (cell, action) in self.closed_passages:
                cells.add(cell)
        for blocked_cell in self._pending_reopen_candidate_cells():
            for action, (delta_row, delta_col) in ACTION_DELTA.items():
                neighbor = (blocked_cell[0] - delta_row, blocked_cell[1] - delta_col)
                if neighbor[0] >= 0 and neighbor[1] >= 0:
                    cells.add(neighbor)
        return cells

    def _candidate_ready_for_recheck(self, candidate):
        if candidate["probes"] >= self.reopen_probe_limit:
            return False
        return self.steps_count - candidate["confirmed_step"] >= self.reopen_confirm_age

    def _pending_reopen_candidate_cells(self):
        return {
            cell
            for cell, candidate in self.reopen_candidates.items()
            if self._candidate_ready_for_recheck(candidate)
        }

    def _probe_action_toward_reopen_candidate(self, state):
        pending_cells = self._pending_reopen_candidate_cells()
        if not pending_cells:
            return None
        state_key = tuple(int(x) for x in state)
        for action in range(self.action_space.n):
            target = self._action_target(state_key, action)
            if target in pending_cells:
                return int(action)
        return None

    def _map_limit(self, state):
        max_row = int(state[0])
        max_col = int(state[1])
        if self.goal_pos is not None:
            max_row = max(max_row, int(self.goal_pos[0]))
            max_col = max(max_col, int(self.goal_pos[1]))
        for cell, _action, _status in self.occupancy_map.known_edges():
            max_row = max(max_row, cell[0])
            max_col = max(max_col, cell[1])
        for cell in self.visited_cells:
            max_row = max(max_row, cell[0])
            max_col = max(max_col, cell[1])
        return max_row + 1, max_col + 1

    def _occupancy_step_target(self, cell, action, row_limit, col_limit):
        delta_row, delta_col = ACTION_DELTA[int(action)]
        target = (cell[0] + delta_row, cell[1] + delta_col)
        if not (0 <= target[0] < row_limit and 0 <= target[1] < col_limit):
            return None
        if self.occupancy_map.is_blocked(cell, action):
            return None
        return target

    def _step_toward_closed_passage_recheck(self, state):
        """回到待复查的旧通道，再观察它是否已经重新打开。"""
        target_cells = self._pending_closed_passage_cells()
        if not target_cells:
            return None

        start = tuple(int(x) for x in state)
        if start in target_cells:
            return None

        row_limit, col_limit = self._map_limit(state)
        queue = [(start, None)]
        visited = {start}
        while queue:
            cell, first_action = queue.pop(0)
            for action in range(self.action_space.n):
                target = self._occupancy_step_target(cell, action, row_limit, col_limit)
                if target is None or target in visited:
                    continue
                next_first = action if first_action is None else first_action
                if target in target_cells:
                    return int(next_first)
                visited.add(target)
                queue.append((target, next_first))
        return None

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
        if trigger not in LEVEL3_REPLAN_TRIGGERS:
            raise ValueError(f"Unknown Level-3 replan trigger: {trigger}")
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
            self.occupancy_map, start, next_action, self.planning_size, self.planning_size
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
            self.occupancy_map, start, next_action, self.planning_size, self.planning_size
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
            self.occupancy_map, state, self.goal_pos, self.planning_size, self.planning_size
        )
        plan["goal"] = self._planning_goal()
        self.current_plan = plan
        self.replan_count += 1
        self.last_replan_step = self.steps_count
        self.last_replan_triggers = tuple(
            trigger
            for trigger in LEVEL3_REPLAN_TRIGGERS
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

    def adapt_strategy(self, progress, current_distance):
        """根据性能调整策略 - 更平衡的版本"""
        # 如果没有向目标靠近，适度增加探索率
        if progress <= 0:
            # 降低探索率增加的幅度，从0.1降至0.05
            self.epsilon = min(0.8, self.epsilon + 0.05)
        else:
            # 如果有进展，逐渐降低探索率
            self.epsilon = max(self.epsilon_min, self.epsilon * 0.995)
        
        # 如果距离目标很远，适度增加学习率
        if current_distance > 5:
            # 降低学习率增加的幅度，从0.1降至0.05
            self.alpha = min(0.7, self.alpha + 0.05)
        
        # 如果最近的奖励都很低，更精细地调整探索
        if len(self.recent_rewards) > 0:
            avg_reward = np.mean(self.recent_rewards)
            if avg_reward < -0.5:
                # 根据奖励的严重程度调整探索率
                increase = max(0.05, min(0.15, abs(avg_reward) * 0.1))
                self.epsilon = min(0.8, self.epsilon + increase)
        
        # 更精细地控制Q值重置
        if len(self.recent_confidences) > 0:
            avg_confidence = np.mean(self.recent_confidences)
            if avg_confidence < self.confidence_threshold:
                # 只重置少量状态，并且只重置那些置信度低的状态
                num_to_reset = max(3, min(5, int(len(self.q_table_short_term) * 0.05)))
                
                # 尝试找出置信度低的状态
                low_confidence_states = []
                for state_key in self.q_table_short_term.keys():
                    if tuple(state_key) in self.visit_counts and self.visit_counts[tuple(state_key)] > 2:
                        # 这是一个被多次访问但可能没有好结果的状态
                        low_confidence_states.append(state_key)
                
                # 如果找到了足够的低置信度状态，就重置它们
                if len(low_confidence_states) >= num_to_reset:
                    keys_to_reset = random.sample(low_confidence_states, num_to_reset)
                else:
                    # 否则随机选择
                    keys_to_reset = random.sample(list(self.q_table_short_term.keys()), 
                                                 min(num_to_reset, len(self.q_table_short_term)))
                
                # 不完全重置，而是部分降低Q值
                for key in keys_to_reset:
                    self.q_table_short_term[key] = self.q_table_short_term[key] * 0.5  # 只降低50%

    def _sync_wall_memory(self, updated_edges):
        """Keep wall_memory aligned with the locally updated occupancy edges."""
        for cell, action, status in updated_edges:
            if status == BLOCKED:
                if cell not in self.wall_memory:
                    self.wall_memory[cell] = set()
                    self.wall_memory_age[cell] = {}
                self.wall_memory[cell].add(action)
                self.wall_memory_age[cell][action] = 0
                continue

            if cell in self.wall_memory and action in self.wall_memory[cell]:
                self.wall_memory[cell].remove(action)
                self.wall_memory_age[cell].pop(action, None)
                if not self.wall_memory[cell]:
                    del self.wall_memory[cell]
                    del self.wall_memory_age[cell]

    def _refresh_wall_memory(self):
        """过期 blocked 记忆标成需要复查，保留原状态直到再次观察。"""
        self.occupancy_map.mark_stale_blocked_for_recheck(
            self.steps_count, self.blocked_recheck_age
        )

    def _adapt_to_environment_change(self):
        """检测到变化后提高探索，保留远处仍然正确的占用记忆。"""
        self._raise_exploration_after_change()

        if self.last_conflict_cells:
            skip_edges = set()
            if self.last_locked_edge is not None:
                skip_edges.add(self.last_locked_edge)
            for cell in self.last_conflict_cells:
                self.occupancy_map.mark_cell_blocked_for_recheck(
                    cell,
                    skip_edges=skip_edges,
                    current_step=self.steps_count,
                )

        print(f"Environment change detected at step {self.steps_count}! Adapting strategy...")

    def _transfer_knowledge(self):
        """从短期记忆转移有价值的知识到长期记忆"""
        if not self.q_table_short_term:
            return
        
        # 根据环境稳定性动态调整参数
        visit_threshold = max(3, int(5 * self.environment_stability))
        q_threshold = max(0.3, 0.35 * self.environment_stability)
        transfer_ratio = min(0.4, 0.35 * (1 + self.environment_stability))
        
        # 选择访问频率高且Q值较大的状态
        candidates = []
        for state_key in self.q_table_short_term:
            if state_key in self.visit_counts and self.visit_counts[state_key] > visit_threshold:
                max_q = np.max(self.q_table_short_term[state_key])
                if max_q > q_threshold:
                    candidates.append((state_key, max_q))
        
        # 按Q值排序并选择前transfer_ratio转移
        if candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            num_to_transfer = max(1, int(len(candidates) * transfer_ratio))
            
            for i in range(num_to_transfer):
                state_key = candidates[i][0]
                # 将短期记忆中的知识融合到长期记忆中
                if state_key in self.q_table_long_term:
                    self.q_table_long_term[state_key] = (
                        0.6 * self.q_table_long_term[state_key] +
                        0.4 * self.q_table_short_term[state_key]
                    )
                else:
                    self.q_table_long_term[state_key] = self.q_table_short_term[state_key].copy()
        
        # 添加知识遗忘机制
        self._forget_outdated_knowledge()

    def _forget_outdated_knowledge(self):
        """清除长期记忆中不再有用的知识"""
        if len(self.q_table_long_term) > 800:  # 从1000降低到800
            # 找出访问频率低且Q值低的状态
            candidates_to_forget = []
            for state_key in self.q_table_long_term:
                if state_key not in self.visit_counts or self.visit_counts[state_key] < 3:  # 从2提高到3
                    max_q = np.max(self.q_table_long_term[state_key])
                    if max_q < 0.25:  # 从0.2提高到0.25
                        candidates_to_forget.append((state_key, max_q))
            
            # 按Q值排序并选择前15%遗忘
            if candidates_to_forget:
                candidates_to_forget.sort(key=lambda x: x[1])
                num_to_forget = max(1, int(len(candidates_to_forget) * 0.15))  # 从10%增加到15%
                
                for i in range(num_to_forget):
                    state_key = candidates_to_forget[i][0]
                    del self.q_table_long_term[state_key]

    def step(self, state, action, reward, next_state, done, steps):
        """更新智能体的状态和学习"""
        state_key = tuple(state)
        next_state_key = tuple(next_state)
        
        # 更新环境稳定性估计
        self._update_environment_stability(state, action, next_state)
        
        # 检测环境变化
        if (self.environment_stability < self.environment_stability_threshold and 
            self.steps_count - self.last_env_change_step > self.env_change_cooldown):
            self.env_change_detected = True
            self.last_env_change_step = self.steps_count
            self._adapt_to_environment_change()
        
        # 更新Q值
        if state_key not in self.q_table_short_term:
            self.q_table_short_term[state_key] = self.default_q_values.copy()
        if next_state_key not in self.q_table_short_term:
            self.q_table_short_term[next_state_key] = self.default_q_values.copy()
        
        # 使用短期记忆进行Q学习更新
        old_value = self.q_table_short_term[state_key][action]
        next_max = np.max(self.q_table_short_term[next_state_key])
        
        # 使用优先级经验回放的TD误差作为优先级
        td_error = abs(reward + self.gamma * next_max - old_value)
        
        # 更新Q值
        new_value = old_value + self.alpha * (reward + self.gamma * next_max - old_value)
        self.q_table_short_term[state_key][action] = new_value
        
        # 更新墙壁记忆
        if reward == -1 and np.array_equal(state, next_state):  # 撞墙
            if state_key not in self.wall_memory:
                self.wall_memory[state_key] = []
                self.wall_memory_age[state_key] = {}
            
            if action not in self.wall_memory[state_key]:
                self.wall_memory[state_key].append(action)
                self.wall_memory_age[state_key][action] = 0
        
        # 存储经验到缓冲区（带优先级）
        experience = (state, action, reward, next_state, done)
        if len(self.experience_buffer) < self.max_buffer_size:
            self.experience_buffer.append(experience)
            self.experience_priorities.append(td_error)
        else:
            # 替换优先级最低的经验
            if self.experience_priorities:
                min_priority_idx = np.argmin(self.experience_priorities)
                self.experience_buffer[min_priority_idx] = experience
                self.experience_priorities[min_priority_idx] = td_error
        
        # 反思和总结经验
        self.reflect(state, action, reward, next_state, done, steps)
        
        # 定期更新墙壁记忆
        self.steps_count += 1
        if self.steps_count % self.memory_refresh_freq == 0:
            self._refresh_wall_memory()
        
        # 定期知识转移
        if self.steps_count - self.last_knowledge_transfer_step >= 100:
            self._transfer_knowledge()
            self.last_knowledge_transfer_step = self.steps_count