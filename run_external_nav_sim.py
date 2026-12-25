"""Run the Step-9 MiniGrid scenario through the thin adapter.

The robot goes to the goal, the corridor is blocked mid-route, and the
module must continue until arrival. Level-5 environments are not used.
"""

from external_nav_adapter import ExternalNavAdapter
from external_nav_interface import require_external_nav_interface_frozen
from minigrid_blocked_corridor_env import MINIGRID_BLOCK_XY
from minigrid_external_system import MiniGridExternalSystem

MAX_GRID_STEPS = 80
BLOCK_AFTER_POSE = (3, 1)


def _block_is_visible(observation):
    pose = observation["pose"]
    adjacent = observation["adjacent"]
    neighbors = {
        (pose[0] + 1, pose[1]): adjacent["east"],
        (pose[0], pose[1] + 1): adjacent["south"],
        (pose[0] - 1, pose[1]): adjacent["west"],
        (pose[0], pose[1] - 1): adjacent["north"],
    }
    return neighbors.get(MINIGRID_BLOCK_XY) == "wall"


def run_blocked_corridor_scenario(seed=0):
    require_external_nav_interface_frozen()
    system = MiniGridExternalSystem()
    adapter = ExternalNavAdapter(system.height, system.width)
    observation = system.reset(seed=seed)
    adapter.reset_memory()
    adapter.set_goal_xy(system.goal_xy())

    last_action = None
    blocked = False
    path_before_block = None
    path_after_visible_block = None
    arrived = False
    collisions = 0
    grid_steps = 0
    visited = [system.pose_xy()]

    print(
        f"start pose={system.pose_xy()} goal={system.goal_xy()} "
        f"map={system.height}x{system.width}"
    )

    try:
        for _ in range(MAX_GRID_STEPS):
            command = adapter.step(observation, last_action)
            if path_before_block is None:
                path_before_block = command["path"]
                print(f"path before block={path_before_block}")
            if (
                blocked
                and path_after_visible_block is None
                and _block_is_visible(observation)
            ):
                path_after_visible_block = command["path"]
                print(f"path after visible block={path_after_visible_block}")

            if system.reached_goal():
                arrived = True
                break
            if command["action"] is None:
                break

            previous = system.pose_xy()
            observation = system.execute_chassis_actions(command["chassis_actions"])
            last_action = command["action"]
            grid_steps += 1
            visited.append(system.pose_xy())
            if system.pose_xy() == previous:
                collisions += 1

            if not blocked and system.pose_xy() == BLOCK_AFTER_POSE:
                observation = system.block_corridor()
                blocked = True
                print(
                    f"blocked corridor cell={MINIGRID_BLOCK_XY} "
                    f"pose={system.pose_xy()}"
                )

            if system.reached_goal():
                arrived = True
                break
            if system.truncated:
                break
    finally:
        system.close()

    print(
        f"arrived={int(arrived)} blocked={int(blocked)} "
        f"grid_steps={grid_steps} collisions={collisions} "
        f"final_pose={observation['pose']}"
    )
    print(f"visited={tuple(visited)}")
    if not blocked:
        raise RuntimeError("Scenario ended before the corridor was blocked")
    if not arrived:
        raise RuntimeError("Scenario failed to arrive after the corridor was blocked")
    if path_after_visible_block is None:
        raise RuntimeError("Scenario never saw the blocked corridor cell")
    if MINIGRID_BLOCK_XY in path_after_visible_block:
        raise RuntimeError("Path after seeing the blockage still enters the blocked cell")
    if MINIGRID_BLOCK_XY in visited:
        raise RuntimeError("Chassis entered the blocked corridor cell")
    return {
        "arrived": arrived,
        "blocked": blocked,
        "grid_steps": grid_steps,
        "collisions": collisions,
        "final_pose": observation["pose"],
        "path_before_block": path_before_block,
        "path_after_visible_block": path_after_visible_block,
        "visited": tuple(visited),
    }


if __name__ == "__main__":
    run_blocked_corridor_scenario()
