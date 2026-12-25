"""MiniGrid world used as the Step-9 external simulation.

Copied from MiniGrid EmptyEnv, then changed into a corridor with a
detour. The corridor can be blocked during the run. This file is the
external world, not the Level-5 environment.
"""

from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Goal, Wall
from minigrid.minigrid_env import MiniGridEnv

MINIGRID_SIM_SIZE = 11
MINIGRID_START_XY = (1, 1)
MINIGRID_START_DIR = 0
MINIGRID_GOAL_XY = (9, 1)
MINIGRID_BLOCK_XY = (5, 1)
MINIGRID_CORRIDOR_Y = 1
MINIGRID_DETOUR_Y = 9
MINIGRID_LEFT_SHAFT_X = 1
MINIGRID_RIGHT_SHAFT_X = 9


class BlockedCorridorEnv(MiniGridEnv):
    """Corridor-and-detour MiniGrid map with a mid-run blockage."""

    def __init__(
        self,
        size=MINIGRID_SIM_SIZE,
        agent_start_pos=MINIGRID_START_XY,
        agent_start_dir=MINIGRID_START_DIR,
        max_steps=None,
        **kwargs,
    ):
        if size != MINIGRID_SIM_SIZE:
            raise ValueError(f"External MiniGrid map size must be {MINIGRID_SIM_SIZE}")
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir
        self.corridor_blocked = False
        self.block_xy = None

        mission_space = MissionSpace(mission_func=self._gen_mission)

        if max_steps is None:
            max_steps = 4 * size**2

        super().__init__(
            mission_space=mission_space,
            grid_size=size,
            see_through_walls=False,
            max_steps=max_steps,
            **kwargs,
        )

    @staticmethod
    def _gen_mission():
        return "get to the green goal square"

    def _gen_grid(self, width, height):
        # Create an empty grid
        self.grid = Grid(width, height)

        # Generate the surrounding walls
        self.grid.wall_rect(0, 0, width, height)

        for x in range(1, width - 1):
            for y in range(1, height - 1):
                self.grid.set(x, y, Wall())

        for x in range(MINIGRID_LEFT_SHAFT_X, MINIGRID_RIGHT_SHAFT_X + 1):
            self.grid.set(x, MINIGRID_CORRIDOR_Y, None)
            self.grid.set(x, MINIGRID_DETOUR_Y, None)
        for y in range(MINIGRID_CORRIDOR_Y, MINIGRID_DETOUR_Y + 1):
            self.grid.set(MINIGRID_LEFT_SHAFT_X, y, None)
            self.grid.set(MINIGRID_RIGHT_SHAFT_X, y, None)

        # Place a goal square on the corridor
        self.put_obj(Goal(), MINIGRID_GOAL_XY[0], MINIGRID_GOAL_XY[1])

        # Place the agent
        if self.agent_start_pos is not None:
            self.agent_pos = self.agent_start_pos
            self.agent_dir = self.agent_start_dir
        else:
            self.place_agent()

        self.corridor_blocked = False
        self.block_xy = None
        self.mission = "get to the green goal square"

    def block_corridor(self, cell=None):
        """Close the main corridor while keeping the detour open."""
        if self.corridor_blocked:
            raise RuntimeError("External corridor is already blocked")
        if cell is None:
            cell = MINIGRID_BLOCK_XY
        block_x, block_y = (int(cell[0]), int(cell[1]))
        if block_y != MINIGRID_CORRIDOR_Y:
            raise ValueError("Corridor block must stay on the main corridor")
        if not (MINIGRID_LEFT_SHAFT_X < block_x < MINIGRID_RIGHT_SHAFT_X):
            raise ValueError("Corridor block must leave the detour shafts open")
        if tuple(int(v) for v in self.agent_pos) == (block_x, block_y):
            raise RuntimeError("Cannot block the corridor cell under the agent")
        if self.grid.get(block_x, block_y) is not None:
            raise RuntimeError("Corridor block cell must be empty before blocking")
        self.grid.set(block_x, block_y, Wall())
        self.corridor_blocked = True
        self.block_xy = (block_x, block_y)
