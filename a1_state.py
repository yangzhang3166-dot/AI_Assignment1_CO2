"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Board state, legal moves, and scoring

@author: CO2 (100564748, 100564746, 100564744, and 100564727)
@date:   25/11/2026
"""

EXAMPLE_GRID = [
    [1, 1, 0, 0, 1],
    [1, 1, 0, 0, 0],
    [0, 0, 1, 1, 1],
    [0, 0, 0, 1, 1],
    [0, 0, 0, 0, 1],
]


class State:

    def __init__(self, grid):
        if len(grid) != 5 or any(len(row) != 5 for row in grid):
            raise ValueError("The board must have 5 rows and 5 columns.")
        if any(type(cell) is not int or cell not in (0, 1)
               for row in grid for cell in row):
            raise ValueError("Each cell must be the integer 0 or 1.")
        # Copy each row so a move cannot change the original grid.
        self.grid = [row[:] for row in grid]

    def __str__(self):
        return "\n".join(" ".join(str(cell) for cell in row)
                         for row in self.grid)

    def copy(self):
        return State(self.grid)

    @staticmethod
    def position(letter):
        """Convert A-Y into a row and column. Z is handled by the game."""
        if not isinstance(letter, str) or len(letter) != 1 or not "A" <= letter <= "Y":
            raise ValueError("A board move must be one uppercase letter A-Y.")
        # Number the cells from A=0 to Y=24. Dividing by 5 gives the row and remainder gives the column.
        return divmod(ord(letter) - ord("A"), 5)

    @staticmethod
    def neighbours(row, column):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r, c = row + dr, column + dc
                # Number the cells from A=0 to Y=24. Dividing by 5 gives the row and remainder gives the column.
                if (dr or dc) and 0 <= r < 5 and 0 <= c < 5:
                    yield r, c

    def legal_moves(self):
        return [chr(ord("A") + 5 * r + c)
                for r in range(5) for c in range(5) if self.grid[r][c]]

    def numRegions(self):
        visited = set()
        regions = 0
        for r in range(5):
            for c in range(5):
                if not self.grid[r][c] or (r, c) in visited:
                    continue
                # Each occupied cell we reach here starts a new region.
                regions += 1
                stack = [(r, c)]
                visited.add((r, c))
                # Use depth-first search to visit every connected cell in this region.
                while stack:
                    row, column = stack.pop()
                    for nr, nc in self.neighbours(row, column):
                        if self.grid[nr][nc] and (nr, nc) not in visited:
                            visited.add((nr, nc))
                            stack.append((nr, nc))
        return regions

    def is_hinger(self, letter):
        row, column = self.position(letter)
        if not self.grid[row][column]:
            return False
        # A cell is a hinger if removing it on a copy increases the number of regions.
        before = self.numRegions()
        trial = self.copy()
        trial.grid[row][column] = 0
        return trial.numRegions() > before

    def numHingers(self):
        return sum(self.is_hinger(letter) for letter in self.legal_moves())

    def move(self, letter):

        row, column = self.position(letter)
        if not self.grid[row][column]:
            raise ValueError(f"Cell {letter} is empty.")
        # Each occupied neighbour costs one point. Removing a hinger earns a 100-point bonus.
        cost = sum(self.grid[r][c] for r, c in self.neighbours(row, column))
        bonus = 100 if self.is_hinger(letter) else 0
        self.grid[row][column] = 0
        return cost, bonus

    def successors(self):

        for letter in self.legal_moves():
            child = self.copy()
            child.move(letter)
            yield child


def tester():
    sa = State(EXAMPLE_GRID)
    print("State s1 from Figure 1.1:")
    print(sa)
    assert sa.numRegions() == 2
    assert len(sa.legal_moves()) == 11
    # Removing Y keeps the region count at two. Removing M next increases it to three.
    assert sa.move("Y") == (2, 0)
    assert sa.numRegions() == 2
    assert sa.is_hinger("M")
    assert sa.move("M") == (3, 100)
    assert sa.numRegions() == 3

    diagonal = State([[int((r, c) in {(0, 0), (1, 1), (2, 2)})
                       for c in range(5)] for r in range(5)])
    assert diagonal.numRegions() == 1
    assert diagonal.numHingers() == 1
    assert diagonal.move("G") == (2, 100)
    assert diagonal.numRegions() == 2
    assert diagonal.move("A") == (0, 0)
    empty = State([[0] * 5 for _ in range(5)])
    assert empty.numRegions() == empty.numHingers() == 0
    assert list(empty.successors()) == []

    original = State(EXAMPLE_GRID)
    children = list(original.successors())
    assert len(children) == 11
    assert original.grid == EXAMPLE_GRID
    assert all(sum(map(sum, child.grid)) == 10 for child in children)
    children[0].grid[4][0] = 1
    assert original.grid[4][0] == 0
    for letter in ("Z", "AA", "a", "", None, "C"):
        before = original.copy()
        try:
            original.move(letter)
        except ValueError:
            assert original.grid == before.grid
        else:
            raise AssertionError(f"Accepted invalid move {letter!r}")
    print("State tests passed.")


if __name__ == "__main__":
    tester()
