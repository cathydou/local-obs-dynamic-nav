"""Small game: the player edits the map, the agent finds its own path.

The agent still sees only the current cell and the four neighbors.
Level 1 allows setup edits only. Later levels add live edits.
The last level is the one where the player adds obstacles while it walks.
A click is rejected if it would cut every path from the agent to the goal.
When the agent first sees a player block on its planned path, the game
highlights that cell and reports the replan.
"""

from collections import deque

import pygame

from benchmark_config import LEVEL4_CONNECT_SEED, episode_seed
from level4_demo import (
    demo_local_observation,
    interactive_env_step,
    make_level4_env,
    make_level4_interactive_agent,
    prepare_level4_episode,
    read_agent_occupancy,
    read_agent_plan,
    true_map_cell_from_mouse,
)
from level4_visualization import Level4Visualization
from occupancy_map import ACTION_DELTA, BLOCKED
from run_benchmark import seed_everything

GAME_LEVELS = (
    {
        "name": "Level 1  Edit first",
        "setup_clicks": 5,
        "live_clicks": 0,
        "max_steps": 70,
        "step_delay_ms": 420,
        "live_while_walking": False,
    },
    {
        "name": "Level 2  Few live edits",
        "setup_clicks": 5,
        "live_clicks": 2,
        "max_steps": 76,
        "step_delay_ms": 420,
        "live_while_walking": False,
    },
    {
        "name": "Level 3  Add blocks while it walks",
        "setup_clicks": 6,
        "live_clicks": 6,
        "max_steps": 84,
        "step_delay_ms": 560,
        "live_while_walking": True,
    },
)
GAME_STEP_DELAY_MS = 420
ALERT_HOLD_MS = 900
GAME_PANEL_TITLES = ("Click cells to edit", "What it remembers", "Its current path")
GAME_LEGEND = (
    "Level 1: edit only before start.    "
    "Last level: add blocks while it walks.    Space: start or pause    R: restart"
)


def setup_message(level):
    setup_clicks = int(level["setup_clicks"])
    live_clicks = int(level["live_clicks"])
    if live_clicks <= 0:
        return (
            f"Before start: {setup_clicks} edits. After start: 0 edits. "
            "Press Space to start."
        )
    if level["live_while_walking"]:
        return (
            f"Before start: {setup_clicks} edits. "
            f"While it walks: {live_clicks} extra edits, not counted in the {setup_clicks}. "
            "Press Space to start."
        )
    return (
        f"Before start: {setup_clicks} edits. "
        f"After start: {live_clicks} extra edits, not counted in the {setup_clicks}. "
        "Press Space to start."
    )


def original_shelf_cells(maze):
    cells = set()
    for row in range(maze.shape[0]):
        for col in range(maze.shape[1]):
            if int(maze[row, col]) == 1:
                cells.add((row, col))
    return cells


def editable_aisle_cells(maze, agent_pos, goal_pos, player_blocks, shelf_cells):
    agent_cell = tuple(int(x) for x in agent_pos)
    goal_cell = tuple(int(x) for x in goal_pos)
    cells = set()
    for row in range(maze.shape[0]):
        for col in range(maze.shape[1]):
            cell = (row, col)
            if cell == agent_cell or cell == goal_cell:
                continue
            if cell in shelf_cells:
                continue
            if int(maze[row, col]) == 1 and cell not in player_blocks:
                continue
            cells.add(cell)
    return cells


def path_exists(maze, start, goal):
    start = tuple(int(x) for x in start)
    goal = tuple(int(x) for x in goal)
    if start == goal:
        return True
    height, width = maze.shape
    seen = {start}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for next_row, next_col in (
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
        ):
            cell = (next_row, next_col)
            if cell in seen:
                continue
            if not (0 <= next_row < height and 0 <= next_col < width):
                continue
            if int(maze[next_row, next_col]) == 1:
                continue
            if cell == goal:
                return True
            seen.add(cell)
            queue.append(cell)
    return False


def known_blocked_cells(agent):
    blocked = set()
    for cell, action, status in read_agent_occupancy(agent):
        if status != BLOCKED:
            continue
        delta_row, delta_col = ACTION_DELTA[int(action)]
        blocked.add((int(cell[0]) + delta_row, int(cell[1]) + delta_col))
    return blocked


def discovered_player_blocks(agent, player_blocks):
    return set(player_blocks) & known_blocked_cells(agent)


def plan_cells(plan):
    if not plan:
        return []
    return [tuple(int(x) for x in cell) for cell in plan.get("path") or []]


def discovery_alert(agent, player_blocks, seen_blocks, plan_before):
    discovered = discovered_player_blocks(agent, player_blocks)
    newly = discovered - seen_blocks
    plan_after = read_agent_plan(agent)
    alert_cell = None
    alert_message = None
    old_path = plan_cells(plan_before)
    new_path = plan_cells(plan_after)
    for cell in newly:
        on_old_path = cell in old_path
        first_plan_avoids = plan_before is None and cell not in new_path
        if not on_old_path and not first_plan_avoids:
            continue
        alert_cell = cell
        if plan_after is None:
            alert_message = "No path"
        else:
            alert_message = "Path blocked -> detour"
        break
    return discovered, alert_cell, alert_message


def try_toggle_player_block(
    env,
    cell,
    player_blocks,
    setup_blocks,
    live_blocks,
    shelf_cells,
    setup_left,
    live_left,
    started,
    live_budget,
):
    if cell is None:
        return False, None, 0, 0
    if started and live_budget <= 0:
        return False, "No live edits this level", 0, 0
    agent_cell = tuple(int(x) for x in env.current_pos)
    goal_cell = tuple(int(x) for x in env.goal_pos)
    if cell == agent_cell or cell == goal_cell:
        return False, "Its cell and the goal cannot be changed", 0, 0
    if cell in shelf_cells:
        return False, "Yellow shelves cannot be changed", 0, 0

    opening = cell in player_blocks
    if not opening:
        if not started and setup_left <= 0:
            return False, "No setup edits left", 0, 0
        if started and live_left <= 0:
            return False, "No live edits left", 0, 0

    env.maze[cell] = 0 if opening else 1
    if opening:
        player_blocks.remove(cell)
        env.obstacle_positions.discard(cell)
        setup_refund = 1 if cell in setup_blocks else 0
        live_refund = 1 if cell in live_blocks else 0
        setup_blocks.discard(cell)
        live_blocks.discard(cell)
        return True, "Block removed", -setup_refund, -live_refund

    if not path_exists(env.maze, env.current_pos, env.goal_pos):
        env.maze[cell] = 0
        return False, "That would cut every path", 0, 0
    player_blocks.add(cell)
    env.obstacle_positions.add(cell)
    if started:
        live_blocks.add(cell)
        return True, "Block placed", 0, 1
    setup_blocks.add(cell)
    return True, "Block placed", 1, 0


def hover_cell_from_mouse(viz):
    return true_map_cell_from_mouse(viz, pygame.mouse.get_pos())


def budget_text(started, setup_left, setup_budget, live_left, live_budget):
    if not started:
        if live_budget <= 0:
            return f"Before start: {setup_left}/{setup_budget}    After start: 0"
        return (
            f"Before start: {setup_left}/{setup_budget}    "
            f"After start extra: {live_budget}"
        )
    if live_budget <= 0:
        return "After start: 0 edits left"
    return f"After start extra: {live_left}/{live_budget}"


def alert_is_active(alert_cell, alert_until):
    return alert_cell is not None and pygame.time.get_ticks() < alert_until


def draw_game_frame(
    viz,
    env,
    agent,
    steps,
    level,
    setup_left,
    live_left,
    started,
    player_blocks,
    shelf_cells,
    message,
    highlight_cell=None,
):
    blink_on = True
    if highlight_cell is not None:
        blink_on = (pygame.time.get_ticks() // 140) % 2 == 0
    viz.draw(
        true_maze=env.maze,
        occupancy_edges=read_agent_occupancy(agent),
        plan=read_agent_plan(agent),
        agent_pos=tuple(int(x) for x in env.current_pos),
        goal_pos=tuple(int(x) for x in env.goal_pos),
        blocked_cell=None,
        status_lines=[
            level["name"],
            budget_text(
                started,
                setup_left,
                int(level["setup_clicks"]),
                live_left,
                int(level["live_clicks"]),
            ),
            f"Walked {steps}",
            message,
        ],
        player_blocks=player_blocks,
        legend=GAME_LEGEND,
        panel_titles=GAME_PANEL_TITLES,
        hover_cell=hover_cell_from_mouse(viz),
        editable_cells=editable_aisle_cells(
            env.maze,
            env.current_pos,
            env.goal_pos,
            player_blocks,
            shelf_cells,
        ),
        highlight_cell=highlight_cell,
        highlight_blink=blink_on,
    )


def handle_game_events(
    viz,
    env,
    player_blocks,
    setup_blocks,
    live_blocks,
    shelf_cells,
    setup_left,
    live_left,
    started,
    live_budget,
):
    restart = False
    continue_round = False
    setup_spent = 0
    live_spent = 0
    notice = None
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            viz.running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE:
                viz.paused = not viz.paused
            elif event.key == pygame.K_ESCAPE:
                viz.running = False
            elif event.key == pygame.K_r:
                restart = True
            elif event.key in (pygame.K_RETURN, pygame.K_n):
                continue_round = True
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            cell = true_map_cell_from_mouse(viz, event.pos)
            changed, notice, setup_cost, live_cost = try_toggle_player_block(
                env,
                cell,
                player_blocks,
                setup_blocks,
                live_blocks,
                shelf_cells,
                setup_left - setup_spent,
                live_left - live_spent,
                started,
                live_budget,
            )
            if changed:
                setup_spent += setup_cost
                live_spent += live_cost
    return viz.running, restart, continue_round, setup_spent, live_spent, notice


def play_level(viz, level, step_delay_ms=GAME_STEP_DELAY_MS, next_level_name=None):
    env = make_level4_env(LEVEL4_CONNECT_SEED, "permanent_block")
    agent = make_level4_interactive_agent(env)
    prepare_level4_episode(env, agent, episode_seed(LEVEL4_CONNECT_SEED, 0))
    env.max_steps = int(level["max_steps"])
    shelf_cells = original_shelf_cells(env.maze)
    player_blocks = set()
    setup_blocks = set()
    live_blocks = set()
    setup_left = int(level["setup_clicks"])
    live_left = int(level["live_clicks"])
    live_budget = int(level["live_clicks"])
    steps = 0
    outcome = None
    started = False
    viz.paused = True
    message = setup_message(level)
    last_notice = None
    seen_blocks = set()
    alert_cell = None
    alert_until = 0
    alert_message = None

    def current_highlight():
        if alert_is_active(alert_cell, alert_until):
            return alert_cell
        return None

    def apply_discovery(plan_before):
        nonlocal seen_blocks, alert_cell, alert_until, alert_message, message
        seen_blocks, new_cell, new_message = discovery_alert(
            agent, player_blocks, seen_blocks, plan_before
        )
        if new_cell is None:
            return
        alert_cell = new_cell
        alert_until = pygame.time.get_ticks() + ALERT_HOLD_MS
        alert_message = new_message
        message = new_message

    try:
        while viz.running and outcome is None:
            running, restart, _, setup_spent, live_spent, notice = handle_game_events(
                viz,
                env,
                player_blocks,
                setup_blocks,
                live_blocks,
                shelf_cells,
                setup_left,
                live_left,
                started,
                live_budget,
            )
            setup_left -= setup_spent
            live_left -= live_spent
            if notice:
                last_notice = notice
                message = notice
            if not running:
                return "quit"
            if restart:
                return "restart"

            observation = demo_local_observation(env)
            if viz.paused:
                if not notice:
                    if alert_is_active(alert_cell, alert_until) and alert_message:
                        message = alert_message
                    elif last_notice:
                        message = last_notice
                    elif not started:
                        message = setup_message(level)
                    else:
                        if live_budget <= 0:
                            message = "Paused. No edits while it walks. Space to continue"
                        else:
                            message = (
                                f"Paused. After-start extra edits left: {live_left}. "
                                "Space to continue"
                            )
                draw_game_frame(
                    viz,
                    env,
                    agent,
                    steps,
                    level,
                    setup_left,
                    live_left,
                    started,
                    player_blocks,
                    shelf_cells,
                    message,
                    highlight_cell=current_highlight(),
                )
                pygame.time.wait(50)
                continue

            started = True
            if not notice and not alert_is_active(alert_cell, alert_until):
                if live_budget <= 0:
                    message = "It is walking. This level has no edits after start"
                elif level["live_while_walking"]:
                    message = (
                        f"It is walking. You can still add {live_left} obstacles. "
                        "These are extra, not part of the before-start edits"
                    )
                else:
                    message = (
                        f"It is walking. After-start extra edits left: {live_left}"
                    )
            plan_before = read_agent_plan(agent)
            action = agent.select_action(observation)
            apply_discovery(plan_before)
            draw_game_frame(
                viz,
                env,
                agent,
                steps,
                level,
                setup_left,
                live_left,
                started,
                player_blocks,
                shelf_cells,
                message,
                highlight_cell=current_highlight(),
            )
            position = tuple(int(x) for x in env.current_pos)
            goal = tuple(int(x) for x in env.goal_pos)
            if position == goal:
                outcome = "win"
                message = f"It arrived in {steps} steps"
                break
            if action is None:
                outcome = "lose"
                message = "It has no path"
                break
            if steps >= int(level["max_steps"]):
                outcome = "lose"
                message = "Step cap reached before arrival"
                break

            if step_delay_ms:
                pygame.time.wait(step_delay_ms)
                running, restart, _, setup_spent, live_spent, notice = handle_game_events(
                    viz,
                    env,
                    player_blocks,
                    setup_blocks,
                    live_blocks,
                    shelf_cells,
                    setup_left,
                    live_left,
                    True,
                    live_budget,
                )
                live_left -= live_spent
                if notice:
                    last_notice = notice
                    message = notice
                if not running:
                    return "quit"
                if restart:
                    return "restart"
                observation = demo_local_observation(env)

            plan_before = read_agent_plan(agent)
            next_observation, reward, done, _, _ = interactive_env_step(env, action)
            agent.learn(observation, action, reward, next_observation, done, steps)
            apply_discovery(plan_before)
            steps += 1
            if tuple(int(x) for x in env.current_pos) == goal:
                outcome = "win"
                message = f"It arrived in {steps} steps"
            elif steps >= int(level["max_steps"]):
                outcome = "lose"
                message = "Step cap reached before arrival"

        last_level = next_level_name is None
        if outcome == "win" and last_level:
            message = "All levels cleared. R: play again    ESC: quit"
        elif outcome == "win":
            message = f"{level['name']} cleared. Starting {next_level_name}..."
        elif outcome == "lose":
            message = "It did not reach the goal. R: retry"
        else:
            return "quit"

        hold_until = pygame.time.get_ticks() + (
            1800 if outcome == "win" and not last_level else 0
        )
        while viz.running:
            draw_game_frame(
                viz,
                env,
                agent,
                steps,
                level,
                setup_left,
                live_left,
                started,
                player_blocks,
                shelf_cells,
                message,
                highlight_cell=current_highlight(),
            )
            running, restart, continue_round, _, _, _ = handle_game_events(
                viz,
                env,
                player_blocks,
                setup_blocks,
                live_blocks,
                shelf_cells,
                0,
                0,
                True,
                0,
            )
            if not running:
                return "quit"
            if outcome == "win" and last_level:
                if restart:
                    print(f"{level['name']} result=replay steps={steps}", flush=True)
                    return "replay"
            elif outcome == "win":
                if continue_round or pygame.time.get_ticks() >= hold_until:
                    print(f"{level['name']} result=win steps={steps}", flush=True)
                    return outcome
            elif restart:
                print(f"{level['name']} result=restart steps={steps}", flush=True)
                return "restart"
            elif outcome == "lose" and continue_round:
                print(f"{level['name']} result=lose steps={steps}", flush=True)
                return outcome
            pygame.time.wait(50)
        return "quit"
    finally:
        env.close()


def run_map_game(step_delay_ms=GAME_STEP_DELAY_MS):
    print("Map edit game")
    print("  You change the map. It finds its own path.")
    print("  Level 1: 5 edits before start, 0 after start.")
    print("  Level 2: 5 edits before start, then 2 extra after start.")
    print("  Level 3: 6 edits before start, then 6 extra while it walks.")
    print("  If it reaches the goal, the level is cleared.")
    print("  R restart, Enter next, ESC quit")

    seed_everything(LEVEL4_CONNECT_SEED)
    viz = Level4Visualization()
    pygame.display.set_caption("You change the map, it finds the path")
    level_index = 0
    try:
        while viz.running and level_index < len(GAME_LEVELS):
            print(f"Starting {GAME_LEVELS[level_index]['name']}", flush=True)
            next_level_name = None
            if level_index + 1 < len(GAME_LEVELS):
                next_level_name = GAME_LEVELS[level_index + 1]["name"]
            level = GAME_LEVELS[level_index]
            result = play_level(
                viz,
                level,
                step_delay_ms=int(level["step_delay_ms"]),
                next_level_name=next_level_name,
            )
            print(f"Finished {GAME_LEVELS[level_index]['name']} result={result}", flush=True)
            if result == "quit":
                break
            if result == "replay":
                print("All levels cleared", flush=True)
                level_index = 0
                continue
            if result == "restart" or result == "lose":
                continue
            if result == "win":
                level_index += 1
                if level_index >= len(GAME_LEVELS):
                    print("All levels cleared", flush=True)
    finally:
        viz.close()


if __name__ == "__main__":
    run_map_game()
