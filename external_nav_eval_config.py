"""Frozen Step-10 engineering evaluation protocol.

This protocol measures the MiniGrid integration. It is not a Level-5
official result, and it does not use the Level-5 map.
"""

EXTERNAL_EVAL_PROTOCOL_FROZEN = True

EXTERNAL_EVAL_SIM_STACK = "minigrid"
EXTERNAL_EVAL_MAP_SIZE = 11
EXTERNAL_EVAL_START = (1, 1)
EXTERNAL_EVAL_GOAL = (9, 1)
EXTERNAL_EVAL_MAX_GRID_STEPS = 80
EXTERNAL_EVAL_SEEDS = (42, 43, 44, 45, 46)
EXTERNAL_EVAL_EPISODES = 1
# The MiniGrid corridor map is deterministic. Seeds repeat the same
# scenarios so the engineering numbers can be checked for stability.

EXTERNAL_EVAL_SCENARIOS = (
    {"name": "block_x4", "block_xy": (4, 1), "block_after_pose": (2, 1)},
    {"name": "block_x5", "block_xy": (5, 1), "block_after_pose": (3, 1)},
    {"name": "block_x6", "block_xy": (6, 1), "block_after_pose": (4, 1)},
    {"name": "block_x7", "block_xy": (7, 1), "block_after_pose": (5, 1)},
)
# Each scenario blocks one corridor cell ahead of the robot. The
# detour stays open. The Level-5 10x10 shelf map is not used.

EXTERNAL_EVAL_MODULE_METHOD = "local_update_replan"
EXTERNAL_EVAL_ORIGINAL_METHOD = "static_prior_map_follow"
EXTERNAL_EVAL_METHODS = (
    EXTERNAL_EVAL_MODULE_METHOD,
    EXTERNAL_EVAL_ORIGINAL_METHOD,
)
# local_update_replan updates occupancy from local observation and
# returns a new path after the map becomes stale.
# static_prior_map_follow is the original external navigation: plan
# once on the stored map, follow that path, and stop when the stored
# map is stale.

EXTERNAL_EVAL_METRICS = (
    "arrival",
    "recovery_steps",
    "collisions_after_event",
    "manual_map_update_needed",
)
# arrival: final pose equals the goal.
# recovery_steps: grid steps from the corridor block to arrival;
# blank if the episode failed.
# collisions_after_event: chassis moves that did not change pose
# after the corridor block.
# manual_map_update_needed: 1 when arrival still requires a person
# to rewrite the stored map.

EXTERNAL_EVAL_SUCCESS_RULE = "final_pose_equals_goal"
EXTERNAL_EVAL_RESULTS_DIR = "results"
EXTERNAL_EVAL_EPISODE_LOG = "external_nav_eval_episodes.csv"
EXTERNAL_EVAL_SUMMARY_LOG = "external_nav_eval_summary.csv"
EXTERNAL_EVAL_OFFICIAL_ENTRY = "run_external_nav_eval.py"
EXTERNAL_EVAL_LEVEL5_ENV_REQUIRED = False
EXTERNAL_EVAL_AGENTS_RECEIVE_TRUE_MAP = False
# The original method may use the stored prior map that an external
# system already has. The local-update module must not receive that
# true map.


def require_external_eval_protocol_frozen():
    if not EXTERNAL_EVAL_PROTOCOL_FROZEN:
        raise RuntimeError("External engineering evaluation protocol must be frozen")
    if EXTERNAL_EVAL_SIM_STACK != "minigrid":
        raise ValueError("Step-10 evaluation must run in MiniGrid")
    if EXTERNAL_EVAL_MAP_SIZE != 11:
        raise ValueError("Step-10 MiniGrid map size must stay 11")
    if EXTERNAL_EVAL_START != (1, 1) or EXTERNAL_EVAL_GOAL != (9, 1):
        raise ValueError("Step-10 start and goal must stay on the MiniGrid corridor")
    if EXTERNAL_EVAL_METHODS != (
        "local_update_replan",
        "static_prior_map_follow",
    ):
        raise ValueError("Step-10 methods must compare local update with original static-map follow")
    if EXTERNAL_EVAL_METRICS != (
        "arrival",
        "recovery_steps",
        "collisions_after_event",
        "manual_map_update_needed",
    ):
        raise ValueError("Step-10 metrics do not match the frozen engineering protocol")
    if EXTERNAL_EVAL_LEVEL5_ENV_REQUIRED:
        raise RuntimeError("Step-10 evaluation must not depend on the Level-5 environment")
    if EXTERNAL_EVAL_AGENTS_RECEIVE_TRUE_MAP:
        raise RuntimeError("The local-update module must not receive the true map")
    if len(EXTERNAL_EVAL_SCENARIOS) < 2:
        raise ValueError("Step-10 evaluation must use more than one blocked-corridor scenario")
