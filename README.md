# Hinger Game Rules and AI Search

## A1 – Board State and Scoring

The `State` class in `a1_state.py` represents the board as a 5×5 grid. The letters A–Y label the cells from left to right across each row, starting at the top. A value of `1` means the cell contains a piece, and `0` means it is empty. Pieces are neighbours if they touch horizontally, vertically, or diagonally.

| Method | Purpose |
| --- | --- |
| `legal_moves()` | Returns the letters of all pieces that can be removed. |
| `numRegions()` | Uses depth-first search (DFS) to count the connected regions on the board. |
| `is_hinger(letter)` | Removes a piece on a copy of the board. If the number of connected regions increases, the piece is a *hinger*. |
| `move(letter)` | Removes the piece and returns `(cost, bonus)`. The cost is the number of neighbouring pieces before removal. Removing a hinger earns a 100-point bonus. |
| `successors()` | Generates an independent board state for each legal move. |

On the example board in Figure 1.1, removing `Y` costs 2 points and earns no bonus. The board still has two connected regions. Removing `M` next splits one region in two, increasing the total from two to three. This move earns a 100-point bonus and costs 3 points, for a net gain of 97 points.

## A2 – AI Search Strategies

The `Agent` class in `a2_agent.py` uses `next_move(state, mode)` to return the letter of the piece the AI chooses to remove. It simulates moves on copies of the board and evaluates the difference between the points gained by the two players.

| Strategy | How it works |
| --- | --- |
| `minimax` | Searches ahead to a set depth. The AI chooses the move that gives it the best score difference, assuming the opponent will try to reduce that difference. |
| `alphabeta` | Uses the same scoring rules as Minimax and skips branches that cannot affect the final choice. This is the default strategy, with a search depth of 3 moves. |
| `mcts` | Uses Monte Carlo Tree Search. Each iteration selects a node, expands the tree when possible, simulates the remaining moves, and passes the result back up the tree. After 200 iterations by default, the AI chooses the most visited move. |

## Running the Tests

Both modules use only the Python standard library. Run these commands from the project root:

```bash
python3 a1_state.py
python3 a2_agent.py
```

The first command checks board rules, scoring, and invalid moves. It prints `State tests passed.` when all checks pass. The second command compares the three search strategies and checks cases such as an empty board and a board with one piece. It prints `Agent tests passed.` when all checks pass.

On the example board, Minimax and Alpha-Beta both chose `M` at depth 3 and predicted a score difference of 95 points. Minimax visited 1,112 nodes, while Alpha-Beta visited 140. MCTS also chose `M` after its default 200 iterations.
