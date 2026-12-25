#!/usr/bin/env python3
"""
Level-4 demo visualization.

Copied from simple_maze_demo.py, then changed to show the true map,
the agent occupancy memory, and the current planned path side by side.
The viewer may see the true map. The agent and planner still read only
occupancy edges and the current plan.
"""

import pygame

from benchmark_config import LEVEL4_DISPLAYS, LEVEL4_SIZE
from occupancy_map import ACTION_DELTA, BLOCKED, FREE, UNKNOWN


class Level4Visualization:
    def __init__(self, width=1180, height=560):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("You change the map, it finds the path")

        self.grid_size = LEVEL4_SIZE
        self.cell_size = 36
        self.panel_gap = 28
        self.panel_top = 100
        panel_width = self.cell_size * self.grid_size
        total_width = panel_width * 3 + self.panel_gap * 2
        self.panel_lefts = (
            (width - total_width) // 2,
            (width - total_width) // 2 + panel_width + self.panel_gap,
            (width - total_width) // 2 + (panel_width + self.panel_gap) * 2,
        )

        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.GRAY = (128, 128, 128)
        self.RED = (255, 0, 0)
        self.GREEN = (0, 180, 0)
        self.YELLOW = (255, 255, 0)
        self.UNKNOWN_FILL = (214, 214, 214)
        self.FREE_FILL = (226, 242, 226)
        self.BLOCKED_FILL = (214, 84, 84)
        self.PATH_FILL = (126, 176, 230)
        self.PATH_LINE = (24, 78, 168)
        self.BLOCK_MARK = (230, 120, 20)
        self.PLAYER_BLOCK = (196, 92, 38)
        self.PANEL_BG = (245, 245, 245)
        self.EDIT_MARK = (40, 90, 170)
        self.HOVER = (40, 120, 220)
        self.EDITOR_BORDER = (40, 120, 220)
        self.MEMORY_FREE = (150, 190, 150)
        self.MEMORY_BLOCKED = (196, 140, 140)
        self.ALERT = (220, 48, 32)
        self.ALERT_FILL = (255, 214, 170)

        pygame.font.init()
        self.font = pygame.font.SysFont("Hiragino Sans GB", 18)
        self.title_font = pygame.font.SysFont("Hiragino Sans GB", 22)

        self.running = True
        self.paused = False

        if tuple(LEVEL4_DISPLAYS) != ("true_map", "memory_map", "planned_path"):
            raise RuntimeError("Level-4 visualization must draw the frozen display set")

    def occupancy_cell_status(self, edges, size):
        """Turn agent occupancy edges into a cell view for the memory map."""
        edge_status = {
            (tuple(cell), int(action)): status
            for cell, action, status in edges
        }
        cells = {}
        for row in range(size):
            for col in range(size):
                cell = (row, col)
                visited = False
                blocked_incoming = False
                free_incoming = False
                for action, (delta_row, delta_col) in ACTION_DELTA.items():
                    outgoing = edge_status.get((cell, action), UNKNOWN)
                    if outgoing == FREE:
                        visited = True
                    neighbor = (row - delta_row, col - delta_col)
                    if not (0 <= neighbor[0] < size and 0 <= neighbor[1] < size):
                        continue
                    incoming = edge_status.get((neighbor, action), UNKNOWN)
                    if incoming == FREE:
                        visited = True
                        free_incoming = True
                    elif incoming == BLOCKED:
                        blocked_incoming = True
                if visited or free_incoming:
                    cells[cell] = FREE
                elif blocked_incoming:
                    cells[cell] = BLOCKED
                else:
                    cells[cell] = UNKNOWN
        return cells

    def _cell_rect(self, panel_index, row, col):
        x = self.panel_lefts[panel_index] + col * self.cell_size
        y = self.panel_top + row * self.cell_size
        return x, y, self.cell_size, self.cell_size

    def _cell_center(self, panel_index, cell):
        x, y, _, _ = self._cell_rect(panel_index, int(cell[0]), int(cell[1]))
        return x + self.cell_size // 2, y + self.cell_size // 2

    def _draw_markers(self, panel_index, agent_pos, goal_pos, blocked_cell):
        if blocked_cell is not None:
            x, y, w, h = self._cell_rect(
                panel_index, int(blocked_cell[0]), int(blocked_cell[1])
            )
            pygame.draw.rect(self.screen, self.BLOCK_MARK, (x + 3, y + 3, w - 6, h - 6), 3)

        if goal_pos is not None:
            pygame.draw.circle(
                self.screen,
                self.GREEN,
                self._cell_center(panel_index, goal_pos),
                self.cell_size // 3,
            )

        if agent_pos is not None:
            pygame.draw.circle(
                self.screen,
                self.RED,
                self._cell_center(panel_index, agent_pos),
                self.cell_size // 4,
            )

    def _draw_grid_lines(self, panel_index):
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                pygame.draw.rect(
                    self.screen,
                    self.GRAY,
                    self._cell_rect(panel_index, row, col),
                    1,
                )

    def _draw_memory_edges(self, edges):
        for cell, action, status in edges:
            row, col = int(cell[0]), int(cell[1])
            if not (0 <= row < self.grid_size and 0 <= col < self.grid_size):
                continue
            x, y, w, h = self._cell_rect(1, row, col)
            color = self.MEMORY_FREE if status == FREE else self.MEMORY_BLOCKED
            if status == UNKNOWN:
                continue
            if action == 0:
                pygame.draw.line(self.screen, color, (x + 6, y + 3), (x + w - 6, y + 3), 2)
            elif action == 1:
                pygame.draw.line(self.screen, color, (x + 6, y + h - 3), (x + w - 6, y + h - 3), 2)
            elif action == 2:
                pygame.draw.line(self.screen, color, (x + 3, y + 6), (x + 3, y + h - 6), 2)
            elif action == 3:
                pygame.draw.line(self.screen, color, (x + w - 3, y + 6), (x + w - 3, y + h - 6), 2)

    def _draw_edit_control(self, row, col, placed):
        x, y, w, h = self._cell_rect(0, row, col)
        box = 16
        left = x + (w - box) // 2
        top = y + (h - box) // 2
        if placed:
            pygame.draw.rect(self.screen, self.WHITE, (left, top, box, box))
            pygame.draw.rect(self.screen, self.BLACK, (left, top, box, box), 2)
            pygame.draw.line(
                self.screen, self.BLACK, (left + 3, top + 3), (left + box - 4, top + box - 4), 2
            )
            pygame.draw.line(
                self.screen, self.BLACK, (left + box - 4, top + 3), (left + 3, top + box - 4), 2
            )
        else:
            pygame.draw.rect(self.screen, self.WHITE, (left, top, box, box))
            pygame.draw.rect(self.screen, self.EDIT_MARK, (left, top, box, box), 3)

    def draw_true_map(
        self,
        maze,
        agent_pos,
        goal_pos,
        blocked_cell,
        player_blocks=None,
        hover_cell=None,
        editable_cells=None,
    ):
        player_blocks = set(player_blocks or ())
        editable_cells = set(editable_cells or ())
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                cell = (row, col)
                if cell in player_blocks:
                    color = self.PLAYER_BLOCK
                elif maze[row][col]:
                    color = self.YELLOW
                else:
                    color = self.WHITE
                pygame.draw.rect(self.screen, color, self._cell_rect(0, row, col))
                if cell in editable_cells:
                    self._draw_edit_control(row, col, cell in player_blocks)
        self._draw_grid_lines(0)
        if editable_cells:
            left, top, _, _ = self._cell_rect(0, 0, 0)
            size = self.cell_size * self.grid_size
            pygame.draw.rect(
                self.screen, self.EDITOR_BORDER, (left - 3, top - 3, size + 6, size + 6), 3
            )
        if hover_cell is not None and tuple(hover_cell) in editable_cells:
            pygame.draw.rect(
                self.screen,
                self.HOVER,
                self._cell_rect(0, int(hover_cell[0]), int(hover_cell[1])),
                3,
            )
        self._draw_markers(0, agent_pos, goal_pos, blocked_cell)

    def draw_memory_map(self, edges, agent_pos, goal_pos, blocked_cell):
        cell_status = self.occupancy_cell_status(edges, self.grid_size)
        fills = {
            UNKNOWN: self.UNKNOWN_FILL,
            FREE: self.FREE_FILL,
            BLOCKED: self.BLOCKED_FILL,
        }
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                pygame.draw.rect(
                    self.screen,
                    fills[cell_status[(row, col)]],
                    self._cell_rect(1, row, col),
                )
        self._draw_memory_edges(edges)
        self._draw_grid_lines(1)
        self._draw_markers(1, agent_pos, goal_pos, blocked_cell)

    def draw_planned_path(self, plan, agent_pos, goal_pos, blocked_cell):
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                pygame.draw.rect(self.screen, self.PANEL_BG, self._cell_rect(2, row, col))

        path = []
        if plan and plan.get("path"):
            path = [tuple(int(x) for x in cell) for cell in plan["path"]]
            for cell in path:
                if 0 <= cell[0] < self.grid_size and 0 <= cell[1] < self.grid_size:
                    pygame.draw.rect(
                        self.screen,
                        self.PATH_FILL,
                        self._cell_rect(2, cell[0], cell[1]),
                    )
            if len(path) >= 2:
                points = [self._cell_center(2, cell) for cell in path]
                pygame.draw.lines(self.screen, self.PATH_LINE, False, points, 3)

        self._draw_grid_lines(2)
        self._draw_markers(2, agent_pos, goal_pos, blocked_cell)

    def _draw_alert_cell(self, cell, blink_on):
        if cell is None:
            return
        row, col = int(cell[0]), int(cell[1])
        if not (0 <= row < self.grid_size and 0 <= col < self.grid_size):
            return
        for panel_index in range(3):
            x, y, w, h = self._cell_rect(panel_index, row, col)
            if blink_on:
                overlay = pygame.Surface((w - 4, h - 4), pygame.SRCALPHA)
                overlay.fill((*self.ALERT_FILL, 150))
                self.screen.blit(overlay, (x + 2, y + 2))
            width = 4 if panel_index == 1 else 3
            pygame.draw.rect(self.screen, self.ALERT, (x + 1, y + 1, w - 2, h - 2), width)

    def draw(
        self,
        true_maze,
        occupancy_edges,
        plan,
        agent_pos,
        goal_pos,
        blocked_cell,
        status_lines,
        player_blocks=None,
        legend=None,
        panel_titles=None,
        hover_cell=None,
        editable_cells=None,
        highlight_cell=None,
        highlight_blink=True,
    ):
        self.screen.fill(self.WHITE)

        titles = panel_titles or ("True map", "Memory map", "Planned path")
        for index, title in enumerate(titles):
            text = self.title_font.render(title, True, self.BLACK)
            title_x = self.panel_lefts[index]
            self.screen.blit(text, (title_x, 64))

        self.draw_true_map(
            true_maze,
            agent_pos,
            goal_pos,
            blocked_cell,
            player_blocks=player_blocks,
            hover_cell=hover_cell,
            editable_cells=editable_cells,
        )
        self.draw_memory_map(occupancy_edges, agent_pos, goal_pos, blocked_cell)
        self.draw_planned_path(plan, agent_pos, goal_pos, blocked_cell)
        self._draw_alert_cell(highlight_cell, highlight_blink)

        if status_lines:

            header = "    ".join(status_lines[:-1] if len(status_lines) > 1 else status_lines)
            text = self.font.render(header, True, self.BLACK)
            self.screen.blit(text, (16, 10))
            if len(status_lines) > 1:
                message = self.font.render(status_lines[-1], True, self.BLACK)
                self.screen.blit(message, (16, 34))

        if legend is None:
            legend = (
                "Red: agent    Green: goal    Orange box: current block    "
                "Yellow: shelf    Gray: unknown    Memory edge: green free / red blocked    "
                "Space: pause    ESC: quit"
            )
        legend_surface = self.font.render(legend, True, self.BLACK)
        self.screen.blit(legend_surface, (16, self.height - 32))
        pygame.display.flip()

    def save_frame(self, path):
        pygame.image.save(self.screen, path)

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_ESCAPE:
                    self.running = False
        return self.running

    def close(self):
        self.running = False
        pygame.quit()
