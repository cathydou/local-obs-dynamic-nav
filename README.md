# Local-Observation Dynamic Occupancy Navigation (Python, Gymnasium)

![Level 3 demo: add obstacles while it walks](demo.gif)

An interactive grid-world prototype and benchmark for **partial-observability dynamic navigation**. The agent sees only its current cell and four adjacent neighbors. It does not receive the ground-truth maze. It keeps a directed-edge occupancy memory and replans when a visible cell disagrees with that memory.

## Quick Start

Launch the 3-level playable demo from the project root:

```bash
./maze_env/bin/python level4_demo.py
```

The game uses the fixed 10×10 shelf-aisle map. Start is `(0, 0)`, goal is `(9, 9)`. Click an aisle cell on the left panel to place or remove a player block. Yellow shelves, the agent's current cell, and the goal cannot be changed. A click is ignored if it would cut every remaining path from the agent to the goal. Removing a player block refunds that edit.

* **Level 1:** 5 edits before start, 0 after start.
* **Level 2:** 5 edits before start, then 2 extra live edits while moving. The 2 are separate from the 5.
* **Level 3:** 6 edits before start, then 6 extra live edits while moving. The 6 live edits are separate from the 6 before start.

Press Space to start or pause. If the agent reaches the goal, the level is cleared. If it has no path, or reaches the step cap before arrival, the level is not cleared. `R` restarts the current level during play. After all three levels are cleared, `R` starts again from Level 1. Enter continues after a cleared non-final level or a failed round. Escape quits.

The three panels show:

* **Left (`Click cells to edit`):** Ground-truth map. This is the editable panel.
* **Middle (`What it remembers`):** The agent's occupancy memory so far, built from local observations. It is not limited to the four cells currently in view.
* **Right (`Its current path`):** The current plan, computed from occupancy memory only.

## Engineering Focus

* **Partial observation:** The Level-5 agent and the game agent receive map size, the goal cell, and a local observation `{position, adjacent four cells}`. They do not receive the ground-truth maze or the evaluator shortest path.
* **Local memory update:** A visible blocked or free neighbor updates the corresponding edges and the immediate neighborhood of that cell. Distant unseen edges stay unchanged. This is compared with collision-only occupancy updates in the Level-5 benchmark, and with global memory clearing in the generality and `--hard` checks.
* **Frozen benchmark protocols:** Level-5 runs independent environments per method on permanent block, temporary block, and goal change. Summary files:

  * `results/level5_permanent_block_summary.csv`
  * `results/level5_temporary_block_summary.csv`
  * `results/level5_goal_change_summary.csv`

  Official Level-5 entry: `./maze_env/bin/python run_benchmark.py --level5`

  The harder 20×20 `--hard` logs are partial and archived as-is. Placement constraints stopped that run before a complete official set was written. Files currently present:

  * `results/hard_multi_block_summary.csv`
  * `results/hard_overlapping_temporary_summary.csv`

## Honest Limitations

* Discrete 10×10 / 20×20 grids with deterministic, noise-free 4-neighbor observations.
* Replanning is breadth-first search on the occupancy memory, not D* Lite, and the map is not a probabilistic Bayesian occupancy grid.
* This is a reproducible prototype and visualization, not a robot stack.
