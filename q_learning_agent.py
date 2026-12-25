import numpy as np


class QLearningAgent:
    """Standard stepwise Q-learning baseline."""

    def __init__(self, action_space):
        self.action_space = action_space
        self.q_table = {}
        self.default_q_values = np.zeros(action_space.n)

        self.epsilon = 0.9
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.995
        self.alpha = 0.5
        self.gamma = 0.9

        self.np_random = np.random.default_rng()

    def _state_to_key(self, state):
        return tuple(state)

    def _ensure_state(self, state_key):
        if state_key not in self.q_table:
            self.q_table[state_key] = self.default_q_values.copy()

    def select_action(self, state):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        if self.np_random.random() < self.epsilon:
            return int(self.np_random.integers(self.action_space.n))

        state_key = self._state_to_key(state)
        self._ensure_state(state_key)
        q_values = self.q_table[state_key]
        max_q = np.max(q_values)
        actions = np.where(q_values == max_q)[0]
        return int(self.np_random.choice(actions))

    def learn(self, state, action, reward, next_state, done, steps):
        state_key = self._state_to_key(state)
        next_state_key = self._state_to_key(next_state)
        self._ensure_state(state_key)
        self._ensure_state(next_state_key)

        old_value = self.q_table[state_key][action]
        next_max = np.max(self.q_table[next_state_key])
        target = reward + self.gamma * next_max * (1 - done)
        self.q_table[state_key][action] = old_value + self.alpha * (target - old_value)


class GoalQLearningAgent(QLearningAgent):
    """Q-learning with the same goal-direction bias used by ReflectionAgent."""

    def __init__(self, action_space):
        super().__init__(action_space)
        self.goal_pos = None

    def set_goal_position(self, goal_pos):
        self.goal_pos = np.array(goal_pos)

    def select_action(self, state):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        current_pos = np.array(state)
        goal_direction = self.goal_pos - current_pos
        vertical_dist = abs(goal_direction[0])
        horizontal_dist = abs(goal_direction[1])

        possible_actions = []
        if vertical_dist >= horizontal_dist:
            if goal_direction[0] > 0:
                possible_actions.append(1)
            else:
                possible_actions.append(0)

        if horizontal_dist >= vertical_dist:
            if goal_direction[1] > 0:
                possible_actions.append(3)
            else:
                possible_actions.append(2)

        if not possible_actions:
            return int(self.np_random.integers(self.action_space.n))

        if self.np_random.random() < self.epsilon:
            if possible_actions and self.np_random.random() < 0.7:
                return int(self.np_random.choice(possible_actions))
            return int(self.np_random.integers(self.action_space.n))

        state_key = self._state_to_key(state)
        self._ensure_state(state_key)
        q_values = self.q_table[state_key]
        max_q = np.max(q_values)
        actions = np.where(q_values == max_q)[0]
        return int(self.np_random.choice(actions))


if __name__ == "__main__":
    from dynamic_maze_env import DynamicMazeEnv

    env = DynamicMazeEnv(size=10, obstacle_ratio=0.25, change_frequency=18)
    agent = GoalQLearningAgent(env.action_space)
    state, _ = env.reset()
    agent.set_goal_position(env.goal_pos)
    done = False
    steps = 0
    while not done and steps < env.max_steps:
        action = agent.select_action(state)
        next_state, reward, done, _, _ = env.step(action)
        agent.learn(state, action, reward, next_state, done, steps)
        state = next_state
        steps += 1
