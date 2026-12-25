"""Official Level-0 benchmark protocol.

All official comparisons must use these values. Demo and visualization
scripts are not official evaluation entry points.
"""

SIZE = 10
OBSTACLE_RATIO = 0.25
CHANGE_FREQUENCY = 18
MAX_STEPS = 200
NUM_EPISODES = 100
SEEDS = (42, 43, 44, 45, 46)

VISUALIZATION = False
INDEPENDENT_ENV_PER_METHOD = True
UPDATE_GOAL_ON_RESET = True

OFFICIAL_METHODS = (
    "qlearning",
    "goal_qlearning",
    "reflection",
    "reflection_no_goal_bias",
    "reflection_no_wall_memory",
    "reflection_no_change_detection",
    "reflection_no_dual_memory",
    "static_wall_memory",
    "local_occupancy",
)

LEVEL1_COMPARE_METHODS = (
    "reflection",
    "static_wall_memory",
    "local_occupancy",
)

ABLATION_FLAGS = {
    "reflection": {},
    "reflection_no_goal_bias": {"use_goal_bias": False},
    "reflection_no_wall_memory": {"use_wall_memory": False},
    "reflection_no_change_detection": {"use_change_detection": False},
    "reflection_no_dual_memory": {"use_dual_memory": False},
}

ALPHA = 0.5
GAMMA = 0.9
EPSILON = 0.9
EPSILON_MIN = 0.1
EPSILON_DECAY = 0.995

RESULTS_DIR = "results"
EPISODE_LOG_NAME = "level0_episodes.csv"
CHANGE_LOG_NAME = "level0_changes.csv"
SUMMARY_LOG_NAME = "level0_summary.csv"


def episode_seed(run_seed, episode):
    """Derive a unique episode seed so official run seeds do not collide."""
    return int(run_seed) * 10000 + int(episode)


# Official Level-2 protocol.
# Level-0 / Level-1 random-maze values above stay unchanged.
# Later Level-2 steps must implement these values; they must not invent
# a second set of event times, metrics, methods, or result files.

LEVEL2_SIZE = 10
LEVEL2_MAX_STEPS = 200
LEVEL2_NUM_EPISODES = 100
LEVEL2_SEEDS = SEEDS
LEVEL2_VISUALIZATION = False
LEVEL2_INDEPENDENT_ENV_PER_METHOD = True
LEVEL2_UPDATE_GOAL_ON_RESET = True
LEVEL2_ADAPTATION_THRESHOLD = 0.45

# One episode contains one task type and one primary change.
# The change fires at a fixed step. The pre-change shortest path must be
# longer than this step, so no method can finish before the event.
LEVEL2_EVENT_STEP = 12
LEVEL2_TEMPORARY_BLOCK_DURATION = 24
LEVEL2_FALSE_PERMANENT_HORIZON = 24
LEVEL2_RETURN_TO_OLD_PATH_HORIZON = 18

LEVEL2_TASKS = (
    "permanent_block",
    "temporary_block",
    "goal_change",
)

# 1 = shelf, 0 = aisle. Aisles sit on rows/cols 0, 3, 6, 9.
LEVEL2_SHELF_AISLE_MAP = (
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 1, 0, 1, 1, 0, 1, 1, 0),
    (0, 1, 1, 0, 1, 1, 0, 1, 1, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 1, 0, 1, 1, 0, 1, 1, 0),
    (0, 1, 1, 0, 1, 1, 0, 1, 1, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 1, 0, 1, 1, 0, 1, 1, 0),
    (0, 1, 1, 0, 1, 1, 0, 1, 1, 0),
    (0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
)
LEVEL2_START = (0, 0)
LEVEL2_INITIAL_GOAL = (9, 9)
LEVEL2_GOAL_CANDIDATES = ((9, 0), (0, 9), (9, 9))

# Evaluator may use shortest path to place the event and to check that a
# path still exists. Agents must not read shortest path or the true map.
LEVEL2_BLOCK_RULE = "first_shortest_path_cell_ahead"
# The blocked cell is the first evaluator shortest-path cell after the
# current position. It must not be the current cell or the current goal.
# After the block, a path from the current position to the goal must remain.
LEVEL2_GOAL_CHANGE_RULE = "first_candidate_not_current_goal_or_position"
# The new goal is the first LEVEL2_GOAL_CANDIDATES cell that is neither
# the current goal nor the current position. The map stays unchanged.

LEVEL2_SUCCESS_RULE = "final_position_equals_current_goal"
LEVEL2_AGENTS_RECEIVE_CHANGE_TYPE = False
LEVEL2_AGENTS_RECEIVE_SHORTEST_PATH = False

# Required Level-2 comparison. local_occupancy is the Level-1 method.
# global_clear is the new baseline: on the same detection signal, wipe
# occupancy memory and Q values, then keep learning.
LEVEL2_METHODS = (
    "qlearning",
    "static_wall_memory",
    "global_clear",
    "local_occupancy",
)
LEVEL2_DETECTION_METHODS = (
    "static_wall_memory",
    "global_clear",
    "local_occupancy",
)

# Shared metrics for every task:
# - success
# - recovery_steps: steps from the primary event to success; blank if failed
# - collisions_after_event
#
# permanent_block:
# - detect_delay: event step -> first confirmation that the blocked cell
#   is unwalkable. Blank if the method has no detector or never confirms.
# - returned_to_old_path: after that confirmation, the agent tries or
#   collides with the blocked cell again within
#   LEVEL2_RETURN_TO_OLD_PATH_HORIZON steps.
# - treated_permanent_as_temporary: the blocked cell is marked free again
#   while it is still blocked.
#
# temporary_block:
# - detect_delay_appear / detect_delay_reopen
# - reopen_rediscovery_steps: reopen -> first successful traverse of the
#   reopened cell. If unfinished, remaining episode steps.
# - treated_temporary_as_permanent: after reopen, the reopened cell is
#   still avoided or still stored as blocked after
#   LEVEL2_FALSE_PERMANENT_HORIZON steps.
# - stale_memory_steps after reopen
#
# goal_change:
# - detect_delay = 0, because the new goal is given to the agent
# - map_retained: unchanged shelf cells keep their previous occupancy
# - treated_goal_change_as_map_failure: occupancy of unchanged shelves is
#   cleared after the goal change
LEVEL2_SHARED_METRICS = (
    "success",
    "recovery_steps",
    "collisions_after_event",
)
LEVEL2_TASK_METRICS = {
    "permanent_block": (
        "detect_delay",
        "returned_to_old_path",
        "treated_permanent_as_temporary",
        "collisions_after_event",
        "recovery_steps",
    ),
    "temporary_block": (
        "detect_delay_appear",
        "detect_delay_reopen",
        "reopen_rediscovery_steps",
        "treated_temporary_as_permanent",
        "stale_memory_steps",
        "collisions_after_event",
        "recovery_steps",
    ),
    "goal_change": (
        "detect_delay",
        "map_retained",
        "treated_goal_change_as_map_failure",
        "collisions_after_event",
        "recovery_steps",
    ),
}

LEVEL2_RESULTS_DIR = RESULTS_DIR
LEVEL2_EPISODE_LOG_NAMES = {
    "permanent_block": "level2_permanent_block_episodes.csv",
    "temporary_block": "level2_temporary_block_episodes.csv",
    "goal_change": "level2_goal_change_episodes.csv",
}
LEVEL2_EVENT_LOG_NAMES = {
    "permanent_block": "level2_permanent_block_events.csv",
    "temporary_block": "level2_temporary_block_events.csv",
    "goal_change": "level2_goal_change_events.csv",
}
LEVEL2_SUMMARY_LOG_NAMES = {
    "permanent_block": "level2_permanent_block_summary.csv",
    "temporary_block": "level2_temporary_block_summary.csv",
    "goal_change": "level2_goal_change_summary.csv",
}


# Official Level-3 protocol.
# Level-0 / Level-1 / Level-2 values above stay unchanged.
# Later Level-3 steps must implement these values; they must not invent
# a second set of maps, planner rules, methods, metrics, or result files.
# This freeze does not implement planning.

# First official Level-3 comparison reuses the frozen Level-2 shelf-aisle
# map, start, goals, event times, success rule, seeds, episodes, and
# max steps. A larger corridor map is a later Level-3 comparison and
# must be frozen before that comparison starts. Warehouse simulation is
# outside Level 3.
LEVEL3_SIZE = LEVEL2_SIZE
LEVEL3_MAX_STEPS = LEVEL2_MAX_STEPS
LEVEL3_NUM_EPISODES = LEVEL2_NUM_EPISODES
LEVEL3_SEEDS = LEVEL2_SEEDS
LEVEL3_VISUALIZATION = False
LEVEL3_INDEPENDENT_ENV_PER_METHOD = True
LEVEL3_UPDATE_GOAL_ON_RESET = True
LEVEL3_EVENT_STEP = LEVEL2_EVENT_STEP
LEVEL3_TEMPORARY_BLOCK_DURATION = LEVEL2_TEMPORARY_BLOCK_DURATION
LEVEL3_FALSE_PERMANENT_HORIZON = LEVEL2_FALSE_PERMANENT_HORIZON
LEVEL3_RETURN_TO_OLD_PATH_HORIZON = LEVEL2_RETURN_TO_OLD_PATH_HORIZON
LEVEL3_TASKS = LEVEL2_TASKS
LEVEL3_SHELF_AISLE_MAP = LEVEL2_SHELF_AISLE_MAP
LEVEL3_START = LEVEL2_START
LEVEL3_INITIAL_GOAL = LEVEL2_INITIAL_GOAL
LEVEL3_GOAL_CANDIDATES = LEVEL2_GOAL_CANDIDATES
LEVEL3_BLOCK_RULE = LEVEL2_BLOCK_RULE
LEVEL3_GOAL_CHANGE_RULE = LEVEL2_GOAL_CHANGE_RULE
LEVEL3_SUCCESS_RULE = LEVEL2_SUCCESS_RULE
LEVEL3_AGENTS_RECEIVE_CHANGE_TYPE = False
LEVEL3_AGENTS_RECEIVE_SHORTEST_PATH = False
LEVEL3_AGENTS_RECEIVE_TRUE_MAP = False

# Evaluator may use the true map and shortest path to place the event
# and to check that a path still exists. Agents and planners must not.
LEVEL3_PLANNER_INPUT = "agent_occupancy_map_only"
# The planner may read only the agent's own occupancy edges:
# unknown / free / blocked, plus needs_recheck. It must not read the
# true map, evaluator BFS, or any Level-2 event placement helper.

LEVEL3_UNKNOWN_EDGE_POLICY = "walkable"
# Unknown and free edges are walkable for goal planning.
LEVEL3_BLOCKED_EDGE_POLICY = "impassable"
# Blocked edges are impassable for goal planning, including edges
# marked needs_recheck. Reopen confirmation may still probe a
# needs_recheck edge as a separate action; after that observation
# the occupancy map is updated and the planner is called again.
LEVEL3_Q_POLICY = "unknown_or_no_occupancy_path"
# If occupancy planning finds a path from the current cell to the
# current goal, the agent follows the next planned action. Q-learning
# and exploration are used only when no such path exists, or when the
# next planned edge is still unknown and the method chooses to explore.
LEVEL3_REPLAN_TRIGGERS = (
    "episode_start",
    "goal_change",
    "occupancy_conflict",
    "reopen_confirmed",
    "planned_edge_invalid",
)
# Replan from the current cell to the current goal after any trigger.
# Do not keep following a path whose next edge is now blocked.
LEVEL3_CONFLICT_UPDATE_SCOPE = "conflict_edge_opposite_and_adjacent_ring"
# On conflict, update only the conflict edge, the opposite reverse
# edge, and the adjacent ring, then replan. Do not wipe the rest of
# the occupancy map. global_clear_plan is the only method allowed to
# wipe occupancy and Q on the same map contradiction:
# occupancy conflict, or the first collision while following the current
# plan. After that wipe, later unknown-wall collisions rebuild the map
# and do not wipe again unless occupancy memory conflicts.

# Required Level-3 comparison.
# local_occupancy is the Level-2 walker after reopen confirmation.
# It remains the pre-planning baseline and must not gain a goal planner.
# local_occupancy_plan keeps the same occupancy updates, then replans.
# global_clear_plan wipes occupancy and Q on the same map contradiction,
# relearns the current transition, then replans. Goal change replans
# without wiping, because the map itself did not change.
LEVEL3_METHODS = (
    "qlearning",
    "local_occupancy",
    "global_clear_plan",
    "local_occupancy_plan",
)
LEVEL3_PLANNING_METHODS = (
    "global_clear_plan",
    "local_occupancy_plan",
)
LEVEL3_DETECTION_METHODS = (
    "local_occupancy",
    "global_clear_plan",
    "local_occupancy_plan",
)

# Shared metrics for every task:
# - success
# - recovery_steps: steps from the primary event to success; blank if failed
# - collisions_after_event
# - replan_count_after_event: blank for methods that do not plan
# - event_to_replan_delay: event -> first replan after the event.
#   Blank if the method does not plan or never replans.
#
# permanent_block:
# - detect_delay
# - returned_to_old_path
# - treated_permanent_as_temporary
# - planned_path_avoids_blocked: after confirmation that the blocked
#   cell is unwalkable, the next planned path does not enter that cell.
#   Blank for methods that do not plan.
# - map_retained: after that confirmation, every occupancy edge known
#   before the event still has the same status. Blank for methods
#   without occupancy memory.
#
# temporary_block:
# - detect_delay_appear / detect_delay_reopen
# - reopen_rediscovery_steps
# - treated_temporary_as_permanent
# - stale_memory_steps after reopen
# - planned_path_reuses_reopened: after the reopened cell is confirmed
#   free, a later planned path may enter that cell. Blank for methods
#   that do not plan, or if the cell is never confirmed free.
#
# goal_change:
# - detect_delay = 0, because the new goal is given to the agent
# - map_retained
# - treated_goal_change_as_map_failure
# - planned_path_targets_new_goal: after the goal change, the next
#   planned path ends at the new goal. Blank for methods that do not plan.
LEVEL3_SHARED_METRICS = (
    "success",
    "recovery_steps",
    "collisions_after_event",
    "replan_count_after_event",
    "event_to_replan_delay",
)
LEVEL3_TASK_METRICS = {
    "permanent_block": (
        "detect_delay",
        "returned_to_old_path",
        "treated_permanent_as_temporary",
        "planned_path_avoids_blocked",
        "map_retained",
        "collisions_after_event",
        "recovery_steps",
        "replan_count_after_event",
        "event_to_replan_delay",
    ),
    "temporary_block": (
        "detect_delay_appear",
        "detect_delay_reopen",
        "reopen_rediscovery_steps",
        "treated_temporary_as_permanent",
        "stale_memory_steps",
        "planned_path_reuses_reopened",
        "collisions_after_event",
        "recovery_steps",
        "replan_count_after_event",
        "event_to_replan_delay",
    ),
    "goal_change": (
        "detect_delay",
        "map_retained",
        "treated_goal_change_as_map_failure",
        "planned_path_targets_new_goal",
        "collisions_after_event",
        "recovery_steps",
        "replan_count_after_event",
        "event_to_replan_delay",
    ),
}

LEVEL3_RESULTS_DIR = RESULTS_DIR
LEVEL3_EPISODE_LOG_NAMES = {
    "permanent_block": "level3_permanent_block_episodes.csv",
    "temporary_block": "level3_temporary_block_episodes.csv",
    "goal_change": "level3_goal_change_episodes.csv",
}
LEVEL3_EVENT_LOG_NAMES = {
    "permanent_block": "level3_permanent_block_events.csv",
    "temporary_block": "level3_temporary_block_events.csv",
    "goal_change": "level3_goal_change_events.csv",
}
LEVEL3_SUMMARY_LOG_NAMES = {
    "permanent_block": "level3_permanent_block_summary.csv",
    "temporary_block": "level3_temporary_block_summary.csv",
    "goal_change": "level3_goal_change_summary.csv",
}

# Official Level-3 results may be written only by headless
# run_benchmark.py. Later Level-3 steps must add that official entry;
# they must not create a second unofficial runner.
LEVEL3_OFFICIAL_ENTRY = "run_benchmark.py"

# Level-3 completion, measured on the frozen 10x10 shelf-aisle map:
# - planning methods stably reach the current goal
# - after a permanent block, the planner produces a new path instead
#   of long wandering
# - recovery is faster than qlearning
# - versus global_clear_plan, local_occupancy_plan has at least one
#   stable advantage in less forgetting or faster recovery
LEVEL3_COMPLETION_MAP = "level2_shelf_aisle"
LEVEL3_LATER_CORRIDOR_MAP_FROZEN = False


# Official Level-4 demo protocol.
# Level-0 / Level-1 / Level-2 / Level-3 official values stay unchanged.
# Level 4 is a demonstration prototype. It does not replace
# run_benchmark.py --level3 official numbers.
# Later Level-4 steps must implement these values; they must not invent
# a second map, agent, task list, display set, or log set.
# This freeze does not build the visualization.

LEVEL4_SIZE = LEVEL3_SIZE
LEVEL4_SHELF_AISLE_MAP = LEVEL3_SHELF_AISLE_MAP
LEVEL4_START = LEVEL3_START
LEVEL4_INITIAL_GOAL = LEVEL3_INITIAL_GOAL
LEVEL4_GOAL_CANDIDATES = LEVEL3_GOAL_CANDIDATES
LEVEL4_TASKS = LEVEL3_TASKS
LEVEL4_MAX_STEPS = LEVEL3_MAX_STEPS
LEVEL4_EVENT_STEP = LEVEL3_EVENT_STEP
LEVEL4_BLOCK_RULE = LEVEL3_BLOCK_RULE
LEVEL4_GOAL_CHANGE_RULE = LEVEL3_GOAL_CHANGE_RULE
# Demo-only temporary-block timing. Official Level-2 / Level-3 keep
# duration 24 and reopen at step 36. The planner currently arrives
# around step 28, so the demo reopens at step 20: after the agent has
# confirmed the closed cell and started the detour, and before arrival.
LEVEL4_TEMPORARY_BLOCK_DURATION = 8
LEVEL4_REOPEN_STEP = LEVEL4_EVENT_STEP + LEVEL4_TEMPORARY_BLOCK_DURATION
LEVEL4_REOPEN_MUST_OCCUR_BEFORE_ARRIVAL = True
# Demo-only reopen wait. Official local_occupancy_plan keeps age 24.
# The demo confirms the closed cell at step 13 and reopens at step 20,
# so age 7 lets the temporary-block demo probe after the reopen and
# before arrival. Permanent-block keeps the official wait.
LEVEL4_REOPEN_CONFIRM_AGE = 7
LEVEL4_TEMPORARY_SHORTCUT_RECOVERY = True

LEVEL4_AGENT = "local_occupancy_plan"
LEVEL4_CONNECT_SEED = 42
LEVEL4_CONNECT_EPISODES_PER_TASK = 1
LEVEL4_UPDATE_GOAL_ON_RESET = True
LEVEL4_HEADLESS_CONNECT = False
LEVEL4_VISUALIZATION = True
# Step 3 opens a window and draws the frozen display set.

LEVEL4_AGENTS_RECEIVE_TRUE_MAP = False
LEVEL4_AGENTS_RECEIVE_SHORTEST_PATH = False
LEVEL4_MANUAL_RESET_REQUIRED = False
LEVEL4_RETRAIN_REQUIRED = False

LEVEL4_DISPLAYS = (
    "true_map",
    "memory_map",
    "planned_path",
)
# The completed demo must show the true map, the agent's own occupancy
# memory, and the current planned path, plus agent, goal, and blocked cell.

LEVEL4_LOG_EVENTS = (
    "change_detected",
    "memory_updated",
    "replanned",
    "arrived",
)
# The demo log records when a change is detected, which occupancy edges
# changed, when the path was replanned, and when the agent arrived.

LEVEL4_MEMORY_SOURCE = "agent_occupancy_map_only"
LEVEL4_PLAN_SOURCE = "agent_current_plan_only"
# The demo may draw the true map for the viewer. The agent and planner
# must still read only the agent's occupancy edges and current plan.

LEVEL4_DEMO_ENTRY = "level4_demo.py"
LEVEL4_OFFICIAL_METRICS_ENTRY = LEVEL3_OFFICIAL_ENTRY
LEVEL4_REOPEN_DEMO_TIMING_FROZEN = True
# This demo timing must not change LEVEL2_TEMPORARY_BLOCK_DURATION,
# LEVEL3_TEMPORARY_BLOCK_DURATION, or ShelfAisleEnv reopen at step 36.


# Official Level-5 protocol.
# Level-0 / Level-1 / Level-2 / Level-3 official values stay unchanged.
# Level-4 demo values stay unchanged.
# Later Level-5 steps must implement these values; they must not invent
# a second map, observation range, task list, method set, or metric set.
# This freeze does not implement local observation.

# Level 5 reuses the frozen Level-3 shelf-aisle map, start, goals,
# event step, success rule, seeds, episodes, and max steps.
# Warehouse simulation is outside Level 5.
LEVEL5_SIZE = LEVEL3_SIZE
LEVEL5_MAX_STEPS = LEVEL3_MAX_STEPS
LEVEL5_NUM_EPISODES = LEVEL3_NUM_EPISODES
LEVEL5_SEEDS = LEVEL3_SEEDS
LEVEL5_VISUALIZATION = False
LEVEL5_INDEPENDENT_ENV_PER_METHOD = True
LEVEL5_UPDATE_GOAL_ON_RESET = True
LEVEL5_EVENT_STEP = LEVEL3_EVENT_STEP
LEVEL5_FALSE_PERMANENT_HORIZON = LEVEL3_FALSE_PERMANENT_HORIZON
LEVEL5_RETURN_TO_OLD_PATH_HORIZON = LEVEL3_RETURN_TO_OLD_PATH_HORIZON
LEVEL5_TASKS = LEVEL3_TASKS
LEVEL5_SHELF_AISLE_MAP = LEVEL3_SHELF_AISLE_MAP
LEVEL5_START = LEVEL3_START
LEVEL5_INITIAL_GOAL = LEVEL3_INITIAL_GOAL
LEVEL5_GOAL_CANDIDATES = LEVEL3_GOAL_CANDIDATES
LEVEL5_BLOCK_RULE = LEVEL3_BLOCK_RULE
LEVEL5_GOAL_CHANGE_RULE = LEVEL3_GOAL_CHANGE_RULE
LEVEL5_SUCCESS_RULE = LEVEL3_SUCCESS_RULE

# Level-5 official temporary-block timing. Official Level-2 / Level-3
# keep duration 24 and reopen at step 36. The current planner arrives
# around step 28, so official reopen at 36 happens after arrival and
# cannot measure shortcut recovery. Level 5 reopens at step 20: after
# the blocked cell can be seen and the detour has started, and before
# arrival. This timing must not change LEVEL2_TEMPORARY_BLOCK_DURATION,
# LEVEL3_TEMPORARY_BLOCK_DURATION, LEVEL4_TEMPORARY_BLOCK_DURATION,
# or ShelfAisleEnv reopen at step 36.
LEVEL5_TEMPORARY_BLOCK_DURATION = 8
LEVEL5_REOPEN_STEP = LEVEL5_EVENT_STEP + LEVEL5_TEMPORARY_BLOCK_DURATION
LEVEL5_REOPEN_MUST_OCCUR_BEFORE_ARRIVAL = True

LEVEL5_AGENTS_RECEIVE_CHANGE_TYPE = False
LEVEL5_AGENTS_RECEIVE_SHORTEST_PATH = False
LEVEL5_AGENTS_RECEIVE_TRUE_MAP = False
LEVEL5_AGENTS_RECEIVE_GOAL = True
# Goal position may be given, because a warehouse pickup point is
# usually known. The true map, shortest path, and change type must not.

LEVEL5_OBSERVATION = "position_and_adjacent_four"
LEVEL5_OBSERVATION_RANGE = 1
LEVEL5_VISIBLE_DIRECTIONS = ("up", "down", "left", "right")
LEVEL5_VISIBLE_CELL_STATES = ("free", "blocked", "off_map")
# Each step the agent receives its current position and the four
# adjacent cells. Each adjacent cell is free, blocked, or off_map.
# Cells outside this range stay unseen. The observation must not
# include the full maze.

LEVEL5_PRIMARY_DETECTION = "local_observation"
LEVEL5_COLLISION_ROLE = "fallback_confirmation"
# A visible blocked cell must update occupancy before the agent enters
# it. A visible free cell that memory still marks blocked must update
# occupancy when it enters range. Collision remains only as fallback
# confirmation when observation did not already confirm the cell.

LEVEL5_REOPEN_CONFIRM_POLICY = "observe_when_visible"
# After a temporary reopen, seeing the reopened cell as free confirms
# it. The Level-3 walk-back wait is not the primary Level-5 confirm.
# Unseen distant blocked edges may stay blocked until they are seen.

LEVEL5_PLANNER_INPUT = "agent_occupancy_map_only"
LEVEL5_MEMORY_SOURCE = "agent_occupancy_map_only"
LEVEL5_UNKNOWN_EDGE_POLICY = LEVEL3_UNKNOWN_EDGE_POLICY
LEVEL5_BLOCKED_EDGE_POLICY = LEVEL3_BLOCKED_EDGE_POLICY
LEVEL5_Q_POLICY = LEVEL3_Q_POLICY
LEVEL5_REPLAN_TRIGGERS = LEVEL3_REPLAN_TRIGGERS + ("visible_occupancy_change",)
# Seeing a blocked next cell, or seeing a remembered blocked cell
# become free, must replan. The planner still reads only occupancy
# edges and the current plan.

LEVEL5_METHODS = (
    "local_occupancy_plan",
    "local_obs_occupancy_plan",
)
LEVEL5_PLANNING_METHODS = LEVEL5_METHODS
LEVEL5_DETECTION_METHODS = LEVEL5_METHODS
LEVEL5_BASELINE_METHOD = "local_occupancy_plan"
LEVEL5_AGENT = "local_obs_occupancy_plan"
# local_occupancy_plan keeps collision-only occupancy updates.
# local_obs_occupancy_plan uses the same planner and updates occupancy
# from local observation first. Both run on the Level-5 tasks.

# Shared metrics for every task:
# - success
# - recovery_steps
# - collisions_after_event
# - replan_count_after_event
# - event_to_replan_delay
# - confirmed_by_observation: the primary change was confirmed by
#   seeing it, before any collision with that cell
# - confirmed_by_collision: the primary change was first confirmed
#   by collision
# - collisions_before_first_confirm
#
# permanent_block also keeps detect_delay, returned_to_old_path,
# treated_permanent_as_temporary, planned_path_avoids_blocked,
# and map_retained.
#
# temporary_block also keeps detect_delay_appear, detect_delay_reopen,
# reopen_rediscovery_steps, treated_temporary_as_permanent,
# stale_memory_steps, and planned_path_reuses_reopened.
#
# goal_change also keeps detect_delay = 0, map_retained,
# treated_goal_change_as_map_failure, and planned_path_targets_new_goal.
LEVEL5_SHARED_METRICS = (
    "success",
    "recovery_steps",
    "collisions_after_event",
    "replan_count_after_event",
    "event_to_replan_delay",
    "confirmed_by_observation",
    "confirmed_by_collision",
    "collisions_before_first_confirm",
)
LEVEL5_TASK_METRICS = {
    "permanent_block": (
        "detect_delay",
        "returned_to_old_path",
        "treated_permanent_as_temporary",
        "planned_path_avoids_blocked",
        "map_retained",
        "collisions_after_event",
        "recovery_steps",
        "replan_count_after_event",
        "event_to_replan_delay",
        "confirmed_by_observation",
        "confirmed_by_collision",
        "collisions_before_first_confirm",
    ),
    "temporary_block": (
        "detect_delay_appear",
        "detect_delay_reopen",
        "reopen_rediscovery_steps",
        "treated_temporary_as_permanent",
        "stale_memory_steps",
        "planned_path_reuses_reopened",
        "collisions_after_event",
        "recovery_steps",
        "replan_count_after_event",
        "event_to_replan_delay",
        "confirmed_by_observation",
        "confirmed_by_collision",
        "collisions_before_first_confirm",
    ),
    "goal_change": (
        "detect_delay",
        "map_retained",
        "treated_goal_change_as_map_failure",
        "planned_path_targets_new_goal",
        "collisions_after_event",
        "recovery_steps",
        "replan_count_after_event",
        "event_to_replan_delay",
        "confirmed_by_observation",
        "confirmed_by_collision",
        "collisions_before_first_confirm",
    ),
}

LEVEL5_RESULTS_DIR = RESULTS_DIR
LEVEL5_EPISODE_LOG_NAMES = {
    "permanent_block": "level5_permanent_block_episodes.csv",
    "temporary_block": "level5_temporary_block_episodes.csv",
    "goal_change": "level5_goal_change_episodes.csv",
}
LEVEL5_EVENT_LOG_NAMES = {
    "permanent_block": "level5_permanent_block_events.csv",
    "temporary_block": "level5_temporary_block_events.csv",
    "goal_change": "level5_goal_change_events.csv",
}
LEVEL5_SUMMARY_LOG_NAMES = {
    "permanent_block": "level5_permanent_block_summary.csv",
    "temporary_block": "level5_temporary_block_summary.csv",
    "goal_change": "level5_goal_change_summary.csv",
}

# Official Level-5 results may be written only by headless
# run_benchmark.py. Later Level-5 steps must add that official entry;
# they must not create a second unofficial runner.
LEVEL5_OFFICIAL_ENTRY = "run_benchmark.py"

# Level-5 completion, measured on the frozen 10x10 shelf-aisle map
# under local observation:
# - the three change tasks can still be completed
# - detection no longer depends mainly on repeated collisions
# - recovery time, collisions, and stale-memory residue are recorded
LEVEL5_COMPLETION_MAP = "level2_shelf_aisle"
LEVEL5_PROTOCOL_FROZEN = True
# This freeze must not change Level-3 official numbers or the
# Level-4 demo entry.


# Generality-check protocol.
# Level-5 official values stay unchanged.
# This check is not a new Level-5 official result.
# Later check steps must use these values; they must not invent a
# second map size, change count, task list, method set, or metric set.

CHECK_HEIGHT = 20
CHECK_WIDTH = 20
CHECK_START = (0, 0)
CHECK_GOAL = (18, 18)
CHECK_LAYOUT_RULE = "random_shelf_aisle_keeping_path"
CHECK_LAYOUT_CLOSE_ATTEMPTS = 24
# Start from the regular shelf-aisle map, then close extra aisle cells
# when start-to-goal connectivity remains. Each episode seed produces
# its own layout.

CHECK_TASKS = (
    "permanent_block",
    "temporary_block",
    "goal_change",
)
CHECK_CHANGE_COUNT_MIN = 3
CHECK_CHANGE_COUNT_MAX = 5
CHECK_FIRST_EVENT_STEP = 6
CHECK_EVENT_INTERVAL = 6
CHECK_TEMPORARY_BLOCK_DURATION = 6
CHECK_BLOCK_RULE = "random_route_cell_keeping_path"
CHECK_BLOCK_MAX_DISTANCE = 4
# The blocked cell is chosen at random from the current evaluator
# shortest path and the open cells beside that path, excluding the
# current cell and the goal. The cell must be within
# CHECK_BLOCK_MAX_DISTANCE of the agent, so a previously seen free
# edge can become blocked. If no nearby route cell can keep a path,
# the same rule chooses from the remaining valid route cells. The
# block must leave an alternate path. Agents must not read that path.
CHECK_GOAL_CHANGE_RULE = "random_reachable_aisle_cell"
CHECK_GOAL_CHANGE_MIN_DISTANCE = 12
# A new goal is a random reachable aisle cell at least
# CHECK_GOAL_CHANGE_MIN_DISTANCE from the agent, so later scheduled
# changes can still fire before arrival.
CHECK_MAX_STEPS = 400
CHECK_NUM_EPISODES = 100
CHECK_SEEDS = SEEDS
CHECK_VISUALIZATION = False
CHECK_INDEPENDENT_ENV_PER_METHOD = True
CHECK_UPDATE_GOAL_ON_RESET = True

CHECK_OBSERVATION = "position_and_adjacent_four"
CHECK_OBSERVATION_RANGE = 1
CHECK_AGENTS_RECEIVE_TRUE_MAP = False
CHECK_AGENTS_RECEIVE_SHORTEST_PATH = False
CHECK_AGENTS_RECEIVE_CHANGE_TYPE = False
CHECK_AGENTS_RECEIVE_GOAL = True

CHECK_METHODS = (
    "local_update_plan",
    "global_clear_obs_plan",
)
CHECK_LOCAL_METHOD = "local_update_plan"
CHECK_GLOBAL_CLEAR_METHOD = "global_clear_obs_plan"
# local_update_plan keeps distant occupancy and updates only the
# observed or conflicting edges. global_clear_obs_plan uses the same
# local observation and planner, but wipes occupancy after a detected
# map change, then replans from the current view. Goal change does
# not wipe memory, because the map itself did not change.

CHECK_SUCCESS_RULE = "final_position_equals_current_goal"
CHECK_SUCCESS_RATE_IS_NOT_THE_PASS_CRITERION = True
# Arrival rate is recorded. The check is not passed or failed by
# whether arrival stays 1.0.

CHECK_SHARED_METRICS = (
    "success",
    "recovery_steps",
    "collisions_after_event",
    "stale_memory_steps",
    "retained_correct_edges",
)
# recovery_steps: steps from the first change to arrival; blank if failed.
# collisions_after_event: collisions after the first change.
# stale_memory_steps: known occupancy edges that disagree with the true map.
# retained_correct_edges: known occupancy edges that still match the true map.

CHECK_RESULTS_DIR = RESULTS_DIR
CHECK_EPISODE_LOG_NAMES = {
    "permanent_block": "generality_permanent_block_episodes.csv",
    "temporary_block": "generality_temporary_block_episodes.csv",
    "goal_change": "generality_goal_change_episodes.csv",
}
CHECK_SUMMARY_LOG_NAMES = {
    "permanent_block": "generality_permanent_block_summary.csv",
    "temporary_block": "generality_temporary_block_summary.csv",
    "goal_change": "generality_goal_change_summary.csv",
}
CHECK_OFFICIAL_ENTRY = "run_benchmark.py"
CHECK_PROTOCOL_FROZEN = True
# This freeze must not change Level-5 official numbers or
# Level5ShelfAisleEnv.


def require_check_protocol_frozen():
    if not CHECK_PROTOCOL_FROZEN:
        raise RuntimeError("Generality-check protocol must be frozen before use")
    if CHECK_HEIGHT != 20 or CHECK_WIDTH != 20:
        raise ValueError("Generality-check map must be 20x20")
    if CHECK_CHANGE_COUNT_MIN != 3 or CHECK_CHANGE_COUNT_MAX != 5:
        raise ValueError("Generality-check change count must be 3 to 5")
    if CHECK_TASKS != ("permanent_block", "temporary_block", "goal_change"):
        raise ValueError("Generality-check tasks must stay the three change tasks")
    if CHECK_METHODS != ("local_update_plan", "global_clear_obs_plan"):
        raise ValueError("Generality-check methods must stay the two frozen planners")
    if CHECK_OBSERVATION != "position_and_adjacent_four":
        raise ValueError("Generality-check observation must stay local four-neighborhood")


def check_change_count(episode_seed_value):
    require_check_protocol_frozen()
    span = CHECK_CHANGE_COUNT_MAX - CHECK_CHANGE_COUNT_MIN + 1
    return CHECK_CHANGE_COUNT_MIN + (int(episode_seed_value) % span)


def check_event_steps(change_count):
    require_check_protocol_frozen()
    change_count = int(change_count)
    if change_count < CHECK_CHANGE_COUNT_MIN or change_count > CHECK_CHANGE_COUNT_MAX:
        raise ValueError(f"Invalid check change count: {change_count}")
    return tuple(
        CHECK_FIRST_EVENT_STEP + index * CHECK_EVENT_INTERVAL
        for index in range(change_count)
    )


# Harder-scenario protocol.
# Level-5 official values stay unchanged.
# The frozen generality-check protocol and its results stay unchanged.
# This check is not a Level-5 official result and not a generality-check
# official result. Later hard-check steps must use these values; they
# must not invent a second map size, change count, task list, method
# set, or metric set.

HARD_HEIGHT = 20
HARD_WIDTH = 20
HARD_START = (0, 0)
HARD_GOAL = (18, 18)
HARD_LAYOUT_RULE = "random_shelf_aisle_keeping_path"
HARD_LAYOUT_CLOSE_ATTEMPTS = 24
# Same 20x20 random shelf-aisle layout as the generality check, so the
# added difficulty comes from the change schedule, not from a new world.

HARD_TASKS = (
    "multi_block",
    "overlapping_temporary",
    "block_and_goal_change",
)
HARD_CHANGE_COUNT_MIN = 6
HARD_CHANGE_COUNT_MAX = 8
HARD_FIRST_EVENT_STEP = 6
HARD_EVENT_INTERVAL = 6
HARD_BLOCKS_PER_EVENT = 2
HARD_TEMPORARY_BLOCK_DURATION = 12
HARD_BLOCK_RULE = "random_route_cell_keeping_path"
HARD_BLOCK_MAX_DISTANCE = 4
HARD_GOAL_CHANGE_MIN_DISTANCE = 12
HARD_BLOCK_MUST_KEEP_PATH = True
# multi_block closes HARD_BLOCKS_PER_EVENT permanent cells at each
# event. overlapping_temporary closes one cell per event and reopens
# it after HARD_TEMPORARY_BLOCK_DURATION steps; duration is longer
# than the event interval, so two temporary blocks can be closed at
# once. block_and_goal_change moves the goal and then closes one cell
# that still leaves a path to the new goal. Every block must leave an
# alternate path. Agents must not read that path.

HARD_MAX_STEPS = 400
HARD_NUM_EPISODES = 100
HARD_SEEDS = SEEDS
HARD_VISUALIZATION = False
HARD_INDEPENDENT_ENV_PER_METHOD = True
HARD_UPDATE_GOAL_ON_RESET = True

HARD_OBSERVATION = "position_and_adjacent_four"
HARD_OBSERVATION_RANGE = 1
HARD_AGENTS_RECEIVE_TRUE_MAP = False
HARD_AGENTS_RECEIVE_SHORTEST_PATH = False
HARD_AGENTS_RECEIVE_CHANGE_TYPE = False
HARD_AGENTS_RECEIVE_GOAL = True

HARD_METHODS = (
    "local_update_plan",
    "global_clear_obs_plan",
)
HARD_LOCAL_METHOD = "local_update_plan"
HARD_GLOBAL_CLEAR_METHOD = "global_clear_obs_plan"
# Same two navigators as the generality check. local_update_plan keeps
# distant occupancy. global_clear_obs_plan wipes occupancy after a
# detected map change. Goal-only change does not wipe memory.

HARD_SUCCESS_RULE = "final_position_equals_current_goal"
HARD_SUCCESS_RATE_IS_NOT_THE_PASS_CRITERION = True
# Arrival rate is recorded. The check asks when local update still
# arrives and when it stops, not whether arrival stays 1.0.

HARD_SHARED_METRICS = (
    "success",
    "recovery_steps",
    "collisions_after_event",
    "stale_memory_steps",
    "retained_correct_edges",
    "stop_reason",
)
# recovery_steps: steps from the first change to arrival; blank if failed.
# collisions_after_event: collisions after the first change.
# stale_memory_steps: known occupancy edges that disagree with the true map.
# retained_correct_edges: known occupancy edges that still match the true map.
# stop_reason: arrived, no_path, or timeout.

HARD_RESULTS_DIR = RESULTS_DIR
HARD_EPISODE_LOG_NAMES = {
    "multi_block": "hard_multi_block_episodes.csv",
    "overlapping_temporary": "hard_overlapping_temporary_episodes.csv",
    "block_and_goal_change": "hard_block_and_goal_change_episodes.csv",
}
HARD_SUMMARY_LOG_NAMES = {
    "multi_block": "hard_multi_block_summary.csv",
    "overlapping_temporary": "hard_overlapping_temporary_summary.csv",
    "block_and_goal_change": "hard_block_and_goal_change_summary.csv",
}
HARD_OFFICIAL_ENTRY = "run_benchmark.py"
HARD_PROTOCOL_FROZEN = True
# This freeze must not change Level-5 official numbers,
# Level5ShelfAisleEnv, or the frozen generality-check results.


def require_hard_protocol_frozen():
    if not HARD_PROTOCOL_FROZEN:
        raise RuntimeError("Harder-scenario protocol must be frozen before use")
    if HARD_HEIGHT != 20 or HARD_WIDTH != 20:
        raise ValueError("Harder-scenario map must be 20x20")
    if HARD_CHANGE_COUNT_MIN != 6 or HARD_CHANGE_COUNT_MAX != 8:
        raise ValueError("Harder-scenario change count must be 6 to 8")
    if HARD_BLOCKS_PER_EVENT != 2:
        raise ValueError("Harder-scenario multi_block must close 2 cells per event")
    if HARD_TEMPORARY_BLOCK_DURATION <= HARD_EVENT_INTERVAL:
        raise ValueError("Harder-scenario temporary duration must overlap later events")
    if HARD_TASKS != (
        "multi_block",
        "overlapping_temporary",
        "block_and_goal_change",
    ):
        raise ValueError("Harder-scenario tasks must stay the three harder tasks")
    if HARD_METHODS != ("local_update_plan", "global_clear_obs_plan"):
        raise ValueError("Harder-scenario methods must stay the two frozen planners")
    if HARD_OBSERVATION != "position_and_adjacent_four":
        raise ValueError("Harder-scenario observation must stay local four-neighborhood")
    if HARD_AGENTS_RECEIVE_TRUE_MAP or HARD_AGENTS_RECEIVE_SHORTEST_PATH:
        raise ValueError("Harder-scenario agents must not receive the true map or shortest path")
    if HARD_AGENTS_RECEIVE_CHANGE_TYPE:
        raise ValueError("Harder-scenario agents must not receive the change type")


def hard_change_count(episode_seed_value):
    require_hard_protocol_frozen()
    span = HARD_CHANGE_COUNT_MAX - HARD_CHANGE_COUNT_MIN + 1
    return HARD_CHANGE_COUNT_MIN + (int(episode_seed_value) % span)


def hard_event_steps(change_count):
    require_hard_protocol_frozen()
    change_count = int(change_count)
    if change_count < HARD_CHANGE_COUNT_MIN or change_count > HARD_CHANGE_COUNT_MAX:
        raise ValueError(f"Invalid hard-check change count: {change_count}")
    return tuple(
        HARD_FIRST_EVENT_STEP + index * HARD_EVENT_INTERVAL
        for index in range(change_count)
    )
