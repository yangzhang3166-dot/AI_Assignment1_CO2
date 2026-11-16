# Group number: CO2
# Student ID:

"""Represent the Hinger board and calculate the effect of a move."""

BOARD_SIZE = 5
MOVE_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXY"
HINGER_BONUS = 100


class State:
    """A board with one counter count for each cell."""

    def __init__(self, grid):
        """Copy the 5 by 5 grid so other states can use it independently."""
        if len(grid) != BOARD_SIZE:
            raise ValueError("The board must have 5 rows.")

        self.grid = []
        for row in grid:
            if len(row) != BOARD_SIZE:
                raise ValueError("Each board row must have 5 cells.")

            copied_row = []
            for count in row:
                if not isinstance(count, int) or count < 0:
                    raise ValueError("Counter counts must be non-negative integers.")
                copied_row.append(count)
            self.grid.append(copied_row)

    def __str__(self):
        """Show each row of counter counts on a separate line."""
        lines = []
        for row in self.grid:
            cells = []
            for count in row:
                cells.append(str(count))
            lines.append(" ".join(cells))
        return "\n".join(lines)

    def _move_position(self, move):
        """Return the active cell selected by a letter, or None."""
        if not isinstance(move, str) or len(move) != 1:
            return None
        if move not in MOVE_LETTERS:
            return None

        index = MOVE_LETTERS.index(move)
        row = index // BOARD_SIZE
        column = index % BOARD_SIZE
        if self.grid[row][column] == 0:
            return None
        return row, column

    def legal_moves(self):
        """List the letters of active cells in alphabetical order."""
        moves = []
        for letter in MOVE_LETTERS:
            if self._move_position(letter) is not None:
                moves.append(letter)
        return moves

    def move(self, move):
        """Remove one counter and return True, or return False for an invalid removal."""
        position = self._move_position(move)
        if position is None:
            return False

        row, column = position
        self.grid[row][column] -= 1
        return True

    def successors(self):
        """Yield a separate board for every legal counter removal."""
        for move in self.legal_moves():
            next_state = State(self.grid)
            next_state.move(move)
            yield next_state

    def _active_neighbors(self, row, column):
        """Yield occupied cells next to a cell, including diagonal neighbors."""
        for next_row in range(row - 1, row + 2):
            if next_row < 0 or next_row >= BOARD_SIZE:
                continue
            for next_column in range(column - 1, column + 2):
                if next_column < 0 or next_column >= BOARD_SIZE:
                    continue
                if next_row == row and next_column == column:
                    continue
                if self.grid[next_row][next_column] > 0:
                    yield next_row, next_column

    def _connected_cells(self, start, excluded=None):
        """Find active cells reachable from start, optionally skipping one cell."""
        visited = {start}
        to_visit = [start]
        while to_visit:
            row, column = to_visit.pop()
            for neighbor in self._active_neighbors(row, column):
                if neighbor != excluded and neighbor not in visited:
                    visited.add(neighbor)
                    to_visit.append(neighbor)
        return visited

    def numRegions(self):
        """Count connected groups of active cells."""
        visited = set()
        region_count = 0
        for row in range(BOARD_SIZE):
            for column in range(BOARD_SIZE):
                cell = (row, column)
                if self.grid[row][column] > 0 and cell not in visited:
                    region_count += 1
                    visited.update(self._connected_cells(cell))
        return region_count

    def _splits_region(self, position, neighbors):
        """Check whether removing the counter would split its active region."""
        row, column = position
        if self.grid[row][column] != 1 or len(neighbors) < 2:
            return False

        # Every piece left after removal contains at least one former neighbor.
        connected = self._connected_cells(neighbors[0], excluded=position)
        for neighbor in neighbors:
            if neighbor not in connected:
                return True
        return False

    def is_hinger(self, move):
        """Check if a legal counter removal would increase the region count."""
        position = self._move_position(move)
        if position is None:
            return False

        row, column = position
        neighbors = list(self._active_neighbors(row, column))
        return self._splits_region(position, neighbors)

    def numHingers(self):
        """Count the cells whose removal would increase the region count."""
        hinger_count = 0
        for move in self.legal_moves():
            if self.is_hinger(move):
                hinger_count += 1
        return hinger_count

    def move_cost(self, move):
        """Count active neighbors before a legal move, or return None."""
        position = self._move_position(move)
        if position is None:
            return None

        row, column = position
        return len(list(self._active_neighbors(row, column)))

    def move_score(self, move):
        """Return the bonus minus the cost of a legal move, or None."""
        position = self._move_position(move)
        if position is None:
            return None

        row, column = position
        neighbors = list(self._active_neighbors(row, column))
        score = -len(neighbors)
        if self._splits_region(position, neighbors):
            score += HINGER_BONUS
        return score


def tester():
    """Check the coursework example, independent successors, and edge cases."""
    sa = State([
        [1, 1, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1],
        [0, 0, 0, 1, 1],
        [0, 0, 0, 0, 1],
    ])
    print(sa)
    assert sa.numRegions() == 2

    next_states = list(sa.successors())
    assert len(next_states) == 11
    assert next_states[0].grid[0][0] == 0
    assert next_states[-1].grid[0][0] == 1
    assert sa.grid[0][0] == 1
    assert sa.grid[4][4] == 1

    # Reproduce the two moves from Figure 1.1 and check their scores.
    assert sa.move_cost("Y") == 2
    assert sa.move_score("Y") == -2
    assert sa.move("Y")
    assert sa.grid[4][4] == 0
    assert sa.numRegions() == 2
    assert sa.numHingers() == 2
    assert sa.is_hinger("M")
    assert sa.move_cost("M") == 3
    assert sa.move_score("M") == 97
    assert sa.move("M")
    assert sa.numRegions() == 3
    assert sa.numHingers() == 0

    # A failed move must leave the board exactly as it was.
    before = str(sa)
    assert not sa.move("M")
    assert not sa.move("AA")
    assert not sa.move("Z")
    assert str(sa) == before

    grid = [
        [1, 2, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    stacked = State(grid)
    assert not stacked.is_hinger("B")
    assert stacked.move("B")
    assert grid[0][1] == 2
    assert stacked.is_hinger("B")
    assert stacked.move("B")
    assert stacked.numRegions() == 2
    assert stacked.move("A")
    assert stacked.move("C")
    assert stacked.numRegions() == 0
    assert stacked.numHingers() == 0
    assert list(stacked.successors()) == []
    print("State tests passed.")


if __name__ == "__main__":
    tester()
