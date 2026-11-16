# Group number: CO2
# Student ID:

"""Computer players for the Hinger game."""

from math import log, sqrt
from random import choice, randrange
from time import perf_counter

from a1_state import HINGER_BONUS, State


SEARCH_DEPTH = 3
MCTS_SIMULATIONS = 240


class _MonteCarloNode:
    """Store one board and what the simulations have found about it."""

    def __init__(self, state, move, turn_sign, score_difference):
        self.state = state
        self.move = move
        # Add points on the AI's turn and subtract them on the opponent's turn.
        self.turn_sign = turn_sign
        self.score_difference = score_difference
        self.untried_moves = state.legal_moves()
        self.children = []
        self.visits = 0
        self.total_result = 0.0

    def select_child(self):
        """Use UCT to balance good results and moves with fewer visits."""
        best_child = None
        best_value = float("-inf")
        log_parent_visits = log(self.visits)

        for child in self.children:
            average = child.total_result / child.visits
            exploration = sqrt(2 * log_parent_visits / child.visits)
            # The opponent prefers moves that reduce the AI's score lead.
            value = self.turn_sign * average + exploration
            if value > best_value:
                best_child = child
                best_value = value

        return best_child

    def expand(self):
        """Add one randomly chosen legal move that is still outside the tree."""
        index = randrange(len(self.untried_moves))
        move = self.untried_moves.pop(index)
        points = self.state.move_score(move)
        next_difference = self.score_difference + self.turn_sign * points

        next_state = State(self.state.grid)
        next_state.move(move)
        child = _MonteCarloNode(next_state, move, -self.turn_sign, next_difference)
        self.children.append(child)
        return child

    def simulate(self):
        """Play random legal moves to the end on a copy of this board."""
        board = State(self.state.grid)
        score_difference = self.score_difference
        turn_sign = self.turn_sign
        legal_moves = board.legal_moves()

        while legal_moves:
            move = choice(legal_moves)
            points = board.move_score(move)
            score_difference += turn_sign * points
            board.move(move)
            turn_sign = -turn_sign
            legal_moves = board.legal_moves()

        # Use one hinger bonus as the unit so UCT can balance score and visits.
        return score_difference / HINGER_BONUS


class Agent:
    """Choose a move using Minimax, Alpha-Beta pruning or MCTS."""

    def __init__(self, name="CO2"):
        """Store the player name and the supported strategies."""
        self.name = name
        self.modes = ["minimax", "alphabeta", "mcts"]

    def __str__(self):
        """Show the player's name."""
        return self.name

    def next_move(self, state, mode="alphabeta"):
        """Return the chosen letter, or None if the board has no counters."""
        if mode not in self.modes:
            raise ValueError("Unknown playing strategy: " + str(mode))

        if mode == "mcts":
            return self._mcts_move(state)

        # The current scores are fixed whichever move we choose, so the search
        # starts at zero and compares only what each player earns from now on.
        use_pruning = mode == "alphabeta"
        best_move, _ = self._search(
            state,
            moves_left=SEARCH_DEPTH,
            my_turn=True,
            score_difference=0,
            use_pruning=use_pruning,
            alpha=float("-inf"),
            beta=float("inf"),
        )
        return best_move

    def _search(self, state, moves_left, my_turn, score_difference,
                use_pruning, alpha, beta):
        """Return the best move and projected point difference from this board."""
        if moves_left == 0:
            return None, score_difference

        legal_moves = state.legal_moves()
        if not legal_moves:
            return None, score_difference

        best_move = None
        if my_turn:
            best_score = float("-inf")
        else:
            best_score = float("inf")

        for move in legal_moves:
            # Work out the points before removing the counter.
            points = state.move_score(move)
            if my_turn:
                next_difference = score_difference + points
            else:
                next_difference = score_difference - points

            # Search on a copy so that trying a move cannot change the real board.
            next_state = State(state.grid)
            next_state.move(move)
            _, reply_score = self._search(
                next_state, moves_left - 1, not my_turn, next_difference,
                use_pruning, alpha, beta,
            )

            # My turns maximise my lead. Opponent turns minimise my lead.
            if my_turn:
                if reply_score > best_score:
                    best_move = move
                    best_score = reply_score
                if use_pruning and best_score > alpha:
                    alpha = best_score
            else:
                if reply_score < best_score:
                    best_move = move
                    best_score = reply_score
                if use_pruning and best_score < beta:
                    beta = best_score

            # If a player already has a better choice elsewhere, stop this branch.
            if use_pruning and alpha >= beta:
                break

        return best_move, best_score

    def _mcts_move(self, state):
        """Run Monte Carlo Tree Search and pick the most visited opening move."""
        root = _MonteCarloNode(state, None, 1, 0)
        if not root.untried_moves:
            return None

        for simulation in range(MCTS_SIMULATIONS):
            node = root
            path = [root]

            # Selection follows existing branches down the tree.
            while not node.untried_moves and node.children:
                node = node.select_child()
                path.append(node)

            # Expansion adds one new branch, unless the board is already empty.
            if node.untried_moves:
                node = node.expand()
                path.append(node)

            result = node.simulate()

            # Backpropagation records the result at every position visited.
            for visited_node in path:
                visited_node.visits += 1
                visited_node.total_result += result

        best_child = root.children[0]
        for child in root.children:
            if child.visits > best_child.visits:
                best_child = child

        return best_child.move


def tester():
    """Check the strategies and compare search times on the same board."""
    agent = Agent("Test agent")
    assert str(agent) == "Test agent"

    empty = State([
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ])
    one_counter = State(empty.grid)
    one_counter.grid[4][4] = 1

    # On this board, removing B splits the three counters into two regions.
    hinger_board = State(empty.grid)
    hinger_board.grid[0] = [1, 1, 1, 0, 0]
    board_before_search = str(hinger_board)

    for mode in agent.modes:
        assert agent.next_move(empty, mode) is None
        assert agent.next_move(one_counter, mode) == "Y"
        move = agent.next_move(hinger_board, mode)
        assert move == "B"
        assert str(hinger_board) == board_before_search
        print(f"{mode} selects {move} on the test board.")

    assert agent.next_move(hinger_board) == "B"

    full_board = State([
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
    ])
    start = perf_counter()
    minimax_move = agent.next_move(full_board, "minimax")
    minimax_time = perf_counter() - start

    start = perf_counter()
    alphabeta_move = agent.next_move(full_board, "alphabeta")
    alphabeta_time = perf_counter() - start

    start = perf_counter()
    mcts_move = agent.next_move(full_board, "mcts")
    mcts_time = perf_counter() - start

    assert minimax_move == alphabeta_move
    assert mcts_move in full_board.legal_moves()
    assert len(full_board.legal_moves()) == 25
    print(f"Full board. Minimax and Alpha-Beta look ahead {SEARCH_DEPTH} moves.")
    print(f"Minimax selects {minimax_move} in {minimax_time:.4f} seconds.")
    print(f"Alpha-Beta selects {alphabeta_move} in {alphabeta_time:.4f} seconds.")
    print(f"MCTS ({MCTS_SIMULATIONS} simulations) selects {mcts_move} "
          f"in {mcts_time:.4f} seconds.")
    print("Agent tests passed.")


if __name__ == "__main__":
    tester()
