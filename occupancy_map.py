UNKNOWN = "unknown"
FREE = "free"
BLOCKED = "blocked"

OPPOSITE_ACTION = {
    0: 1,  # up <-> down
    1: 0,
    2: 3,  # left <-> right
    3: 2,
}

ACTION_DELTA = {
    0: (-1, 0),  # up
    1: (1, 0),   # down
    2: (0, -1),  # left
    3: (0, 1),   # right
}

DIRECTION_ACTION = {
    "up": 0,
    "down": 1,
    "left": 2,
    "right": 3,
}
VISIBLE_CELL_STATES = ("free", "blocked", "off_map")


class OccupancyMap:
    """Local occupancy memory keyed by cell and action.

    Each directed edge stores one of unknown / free / blocked, plus the
    step when that status was last confirmed. Unseen edges stay unknown.
    """

    def __init__(self, n_actions, height, width):
        self.n_actions = int(n_actions)
        self.height = int(height)
        self.width = int(width)
        if self.height <= 0 or self.width <= 0:
            raise ValueError(
                f"Invalid occupancy map bounds: {(self.height, self.width)}"
            )
        self._status = {}
        self._confirmed_step = {}
        self._needs_recheck = {}

    def _cell_key(self, state):
        return tuple(int(x) for x in state)

    def _check_action(self, action):
        action = int(action)
        if action < 0 or action >= self.n_actions:
            raise ValueError(f"Invalid action: {action}")
        return action

    def _edge_key(self, state, action):
        return (self._cell_key(state), self._check_action(action))

    def _target_cell(self, state, action):
        row, col = self._cell_key(state)
        delta_row, delta_col = ACTION_DELTA[self._check_action(action)]
        return (row + delta_row, col + delta_col)

    def _is_on_map(self, cell):
        row, col = cell
        return 0 <= row < self.height and 0 <= col < self.width

    def _incoming_edges(self, cell):
        """Return (neighbor, action_from_neighbor_to_cell) around one cell."""
        row, col = cell
        edges = []
        for action, (delta_row, delta_col) in ACTION_DELTA.items():
            neighbor = (row + delta_row, col + delta_col)
            if self._is_on_map(neighbor):
                edges.append((neighbor, OPPOSITE_ACTION[action]))
        return edges

    def get_status(self, state, action):
        return self._status.get(self._edge_key(state, action), UNKNOWN)

    def get_confirmed_step(self, state, action):
        return self._confirmed_step.get(self._edge_key(state, action))

    def is_unknown(self, state, action):
        return self.get_status(state, action) == UNKNOWN

    def is_free(self, state, action):
        return self.get_status(state, action) == FREE

    def is_blocked(self, state, action):
        return self.get_status(state, action) == BLOCKED

    def is_locked_blocked(self, state, action):
        return self.is_blocked(state, action) and not self.needs_recheck(state, action)

    def needs_recheck(self, state, action):
        return bool(self._needs_recheck.get(self._edge_key(state, action), False))

    def recheck_actions(self, state):
        return [
            action
            for action in range(self.n_actions)
            if self.is_blocked(state, action) and self.needs_recheck(state, action)
        ]

    def pending_recheck_edges(self):
        return [
            (cell, action)
            for (cell, action), flagged in self._needs_recheck.items()
            if flagged and self._status.get((cell, action)) == BLOCKED
        ]

    def reopen_blocked_incomings(self, cell, skip_edges=None):
        """A blocked cell was entered again: stale incoming walls become unknown."""
        return self._reopen_neighborhood(self._cell_key(cell), skip_edges or set())

    def query(self, state, action):
        edge_key = self._edge_key(state, action)
        return {
            "status": self._status.get(edge_key, UNKNOWN),
            "confirmed_step": self._confirmed_step.get(edge_key),
            "needs_recheck": bool(self._needs_recheck.get(edge_key, False)),
        }

    def query_cell(self, state):
        return {
            action: self.query(state, action)
            for action in range(self.n_actions)
        }

    def is_walkable_for_planning(self, state, action):
        """Unknown and free edges are walkable. Blocked edges are not.

        A blocked edge stays impassable even when needs_recheck is true.
        Reopen confirmation may still probe that edge as a separate action.
        """
        return not self.is_blocked(state, action)

    def planning_target(self, state, action):
        """Return the cell reached by this action, without reading a true map."""
        return self._target_cell(state, action)

    def planning_step(self, state, action, height, width):
        """Return the next cell if this edge is on the map and walkable."""
        height = int(height)
        width = int(width)
        if height <= 0 or width <= 0:
            raise ValueError(f"Invalid planning map bounds: {(height, width)}")
        if not self.is_walkable_for_planning(state, action):
            return None
        target = self._target_cell(state, action)
        row, col = target
        if not (0 <= row < height and 0 <= col < width):
            return None
        return target

    def planning_neighbors(self, state, height, width):
        """Walkable planning neighbors from occupancy memory only."""
        neighbors = []
        for action in range(self.n_actions):
            target = self.planning_step(state, action, height, width)
            if target is None:
                continue
            neighbors.append(
                {
                    "action": int(action),
                    "target": target,
                    "status": self.get_status(state, action),
                    "needs_recheck": self.needs_recheck(state, action),
                }
            )
        return neighbors

    def planning_query_cell(self, state, height, width):
        """Planner view of one cell: status, recheck flag, and walkability."""
        height = int(height)
        width = int(width)
        if height <= 0 or width <= 0:
            raise ValueError(f"Invalid planning map bounds: {(height, width)}")
        view = {}
        for action in range(self.n_actions):
            info = self.query(state, action)
            target = self._target_cell(state, action)
            on_map = 0 <= target[0] < height and 0 <= target[1] < width
            info["target"] = target
            info["on_map"] = on_map
            info["walkable"] = bool(
                on_map and self.is_walkable_for_planning(state, action)
            )
            view[action] = info
        return view

    def known_edge_count(self):
        return len(self._status)

    def known_edges(self):
        return [
            (cell, action, status)
            for (cell, action), status in self._status.items()
        ]

    def confirm(self, state, action, status, step):
        if status not in (FREE, BLOCKED):
            raise ValueError(f"Cannot confirm occupancy status: {status}")
        cell = self._cell_key(state)
        if not self._is_on_map(cell):
            raise ValueError(f"Cannot confirm occupancy outside map bounds: {cell}")
        edge_key = self._edge_key(state, action)
        self._status[edge_key] = status
        self._confirmed_step[edge_key] = int(step)
        self._needs_recheck.pop(edge_key, None)

    def lock_blocked(self, state, action, step):
        """Collision confirms this direction is blocked and not walkable."""
        self.confirm(state, action, BLOCKED, step)

    def invalidate(self, state, action):
        edge_key = self._edge_key(state, action)
        self._status.pop(edge_key, None)
        self._confirmed_step.pop(edge_key, None)
        self._needs_recheck.pop(edge_key, None)

    def mark_recheck(self, state, action):
        if self.is_blocked(state, action):
            self._needs_recheck[self._edge_key(state, action)] = True

    def conflict_cells(self, state, action, next_state):
        cells = {self._cell_key(state)}
        if self._cell_key(state) == self._cell_key(next_state):
            target = self._target_cell(state, action)
            if self._is_on_map(target):
                cells.add(target)
        else:
            cells.add(self._cell_key(next_state))
        return cells

    def mark_cell_blocked_for_recheck(self, state, skip_edges=None, current_step=None):
        skip_edges = skip_edges or set()
        cell = self._cell_key(state)
        for action in range(self.n_actions):
            if (cell, action) in skip_edges:
                continue
            if (
                current_step is not None
                and self.get_confirmed_step(cell, action) == int(current_step)
            ):
                continue
            self.mark_recheck(cell, action)
        for neighbor, action_toward in self._incoming_edges(cell):
            if (neighbor, action_toward) in skip_edges:
                continue
            if (
                current_step is not None
                and self.get_confirmed_step(neighbor, action_toward) == int(current_step)
            ):
                continue
            self.mark_recheck(neighbor, action_toward)

    def mark_conflict_neighborhood_for_recheck(self, state, action, next_state):
        skip_edges = {(self._cell_key(state), self._check_action(action))}
        if self._cell_key(state) != self._cell_key(next_state):
            skip_edges.add(
                (self._cell_key(next_state), OPPOSITE_ACTION[self._check_action(action)])
            )
        for cell in self.conflict_cells(state, action, next_state):
            self.mark_cell_blocked_for_recheck(cell, skip_edges)

    def mark_all_blocked_for_recheck(self, current_step=None):
        for edge_key, status in self._status.items():
            if status != BLOCKED:
                continue
            if (
                current_step is not None
                and self._confirmed_step.get(edge_key) == int(current_step)
            ):
                continue
            self._needs_recheck[edge_key] = True

    def mark_stale_blocked_for_recheck(self, current_step, max_age):
        current_step = int(current_step)
        max_age = int(max_age)
        for edge_key, status in self._status.items():
            if status != BLOCKED:
                continue
            confirmed_step = self._confirmed_step.get(edge_key)
            if confirmed_step is None or current_step - confirmed_step >= max_age:
                self._needs_recheck[edge_key] = True

    def _record_update(self, updated, state, action, status):
        updated.append((self._cell_key(state), self._check_action(action), status))

    def _reopen_neighborhood(self, cell, skip_edges):
        """A previously blocked cell is now free: stale incoming walls become unknown."""
        updated = []
        for neighbor, action_toward in self._incoming_edges(cell):
            if (neighbor, action_toward) in skip_edges:
                continue
            if self.get_status(neighbor, action_toward) == BLOCKED:
                self.invalidate(neighbor, action_toward)
                self._record_update(updated, neighbor, action_toward, UNKNOWN)
        return updated

    def _free_neighborhood(self, cell, step, skip_edges):
        """A seen free cell can be entered: every incoming edge becomes free."""
        updated = []
        for neighbor, action_toward in self._incoming_edges(cell):
            if (neighbor, action_toward) in skip_edges:
                continue
            if self.get_status(neighbor, action_toward) != FREE:
                self.confirm(neighbor, action_toward, FREE, step)
                self._record_update(updated, neighbor, action_toward, FREE)
        return updated

    def _block_neighborhood(self, cell, step, skip_edges):
        """A blocked cell cannot be entered: every incoming edge becomes blocked."""
        updated = []
        for neighbor, action_toward in self._incoming_edges(cell):
            if (neighbor, action_toward) in skip_edges:
                continue
            if self.get_status(neighbor, action_toward) != BLOCKED:
                self.confirm(neighbor, action_toward, BLOCKED, step)
                self._record_update(updated, neighbor, action_toward, BLOCKED)
        return updated

    def observe_transition(self, state, action, next_state, step):
        """Update memory from the agent's own movement result.

        A collision confirms the traversed edge and every incoming edge of
        the blocked cell. A conflict with old memory also updates the
        opposite edge. Distant confirmed edges are left unchanged.
        """
        action = self._check_action(action)
        state_key = self._cell_key(state)
        next_key = self._cell_key(next_state)
        old_status = self.get_status(state, action)
        updated = []

        if state_key == next_key:
            conflict = old_status == FREE
            self.lock_blocked(state, action, step)
            self._record_update(updated, state, action, BLOCKED)

            target = self._target_cell(state, action)
            if self._is_on_map(target):
                skip_edges = {(state_key, action)}
                if conflict:
                    opposite = OPPOSITE_ACTION[action]
                    self.lock_blocked(target, opposite, step)
                    self._record_update(updated, target, opposite, BLOCKED)
                    skip_edges.add((target, opposite))
                updated.extend(self._block_neighborhood(target, step, skip_edges))

            return {
                "conflict": conflict,
                "updated": updated,
            }

        opposite = OPPOSITE_ACTION[action]
        old_reverse = self.get_status(next_state, opposite)
        conflict = old_status == BLOCKED or old_reverse == BLOCKED

        self.confirm(state, action, FREE, step)
        self.confirm(next_state, opposite, FREE, step)
        self._record_update(updated, state, action, FREE)
        self._record_update(updated, next_state, opposite, FREE)

        if conflict:
            skip_edges = {(state_key, action), (next_key, opposite)}
            updated.extend(self._reopen_neighborhood(next_key, skip_edges))

        return {
            "conflict": conflict,
            "updated": updated,
        }

    def observe_adjacent(self, state, adjacent, step):
        """Update memory from the four adjacent cells currently in view.

        A visible blocked or off-map cell locks the edge toward it. A
        visible free cell marks that edge free. Distant unseen edges stay
        unchanged.
        """
        if set(adjacent) != set(DIRECTION_ACTION):
            raise ValueError("Local observation must contain the four adjacent directions")

        state_key = self._cell_key(state)
        step = int(step)
        updated = []
        conflict = False

        for direction, cell_state in adjacent.items():
            if cell_state not in VISIBLE_CELL_STATES:
                raise ValueError(f"Unsupported visible cell state: {cell_state}")
            action = DIRECTION_ACTION[direction]
            old_status = self.get_status(state, action)

            if cell_state in ("blocked", "off_map"):
                if old_status == FREE:
                    conflict = True
                if old_status != BLOCKED:
                    self.lock_blocked(state, action, step)
                    self._record_update(updated, state, action, BLOCKED)
                if cell_state == "blocked":
                    target = self._target_cell(state, action)
                    skip_edges = {(state_key, action)}
                    if old_status == FREE:
                        opposite = OPPOSITE_ACTION[action]
                        if self.get_status(target, opposite) != BLOCKED:
                            self.lock_blocked(target, opposite, step)
                            self._record_update(updated, target, opposite, BLOCKED)
                        skip_edges.add((target, opposite))
                    updated.extend(self._block_neighborhood(target, step, skip_edges))
                continue

            target = self._target_cell(state, action)
            opposite = OPPOSITE_ACTION[action]
            old_reverse = self.get_status(target, opposite)
            edge_conflict = old_status == BLOCKED or old_reverse == BLOCKED
            if edge_conflict:
                conflict = True
            if old_status != FREE:
                self.confirm(state, action, FREE, step)
                self._record_update(updated, state, action, FREE)
            if old_reverse != FREE:
                self.confirm(target, opposite, FREE, step)
                self._record_update(updated, target, opposite, FREE)
            skip_edges = {(state_key, action), (self._cell_key(target), opposite)}
            updated.extend(self._free_neighborhood(target, step, skip_edges))

        return {
            "conflict": conflict,
            "updated": updated,
        }

    def reset(self):
        self._status.clear()
        self._confirmed_step.clear()
        self._needs_recheck.clear()
