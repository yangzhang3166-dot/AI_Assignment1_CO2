"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes a State class for Task 1

@author: CO2 (100564748, 100564746, 100564744, and 100564727)
@date:   25/11/2026
"""

"""Compare the search strategies by nodes, run time, search depth and match results."""

import argparse
import csv
import itertools
from pathlib import Path
import random
import time

from a1_state import EXAMPLE_GRID, State
from a2_agent import Agent
from a3_game import play

ROOT = Path(__file__).resolve().parent
SEED = 2026
# A fixed 20-counter mid-game board, so the depth test is not only run on the small example.
MID_GRID = [[1, 1, 0, 1, 1],
            [1, 1, 1, 1, 1],
            [1, 1, 1, 0, 1],
            [1, 1, 0, 1, 1],
            [0, 1, 0, 1, 1]]
PLAYERS = ["Alpha-beta d3", "MCTS 200", "Greedy d1", "Random"]


class RandomAgent(Agent):
    """Baseline player that chooses any legal move at random."""

    def __init__(self, name="Random", seed=1):
        super().__init__(name)
        self.rng = random.Random(seed)

    def next_move(self, state, mode="alphabeta"):
        moves = state.legal_moves()
        return self.rng.choice(moves) if moves else None


class TimedPlayer:
    """Pass moves through from a player and record how long each choice takes."""

    def __init__(self, player):
        self.player = player
        self.name = player.name
        self.mode = player.mode
        self.seconds = 0.0
        self.moves = 0

    def next_move(self, state, mode="alphabeta"):
        started = time.perf_counter()
        letter = self.player.next_move(state, mode)
        self.seconds += time.perf_counter() - started
        self.moves += 1
        return letter


def make_player(name):
    """Build a fresh player for every game, so no search state is shared."""
    if name == "Random":
        return RandomAgent()
    settings = {"Alpha-beta d3": ("alphabeta", 3), "Greedy d1": ("alphabeta", 1),
                "MCTS 200": ("mcts", 3)}
    if name not in settings:
        raise ValueError(f"Unknown player: {name}")
    agent = Agent(name)
    agent.mode, agent.depth = settings[name]
    return agent


def random_boards(count, seed=SEED):
    """Make reproducible starting boards with 10 to 18 counters."""
    rng = random.Random(seed)
    boards = []
    while len(boards) < count:
        grid = [[int(rng.random() < 0.6) for _ in range(5)] for _ in range(5)]
        if 10 <= sum(map(sum, grid)) <= 18:
            boards.append(grid)
    return boards


def depth_experiment(max_depth=5):
    """Count nodes and time for minimax and alpha-beta at each search depth."""
    rows = []
    for board, grid in (("example (10 counters)", EXAMPLE_GRID),
                        ("mid-game (20 counters)", MID_GRID)):
        for depth in range(1, max_depth + 1):
            for mode in ("minimax", "alphabeta"):
                agent = Agent(depth=depth)
                letter = agent.next_move(State(grid), mode)
                rows.append({"board": board, "depth": depth, "mode": mode,
                             "move": letter, "value": agent.last_value,
                             "nodes": agent.nodes_visited,
                             "seconds": round(agent.elapsed_seconds, 4)})
                print(f"{board:24s} depth={depth} {mode:9s}: move={letter}, "
                      f"nodes={agent.nodes_visited}, seconds={agent.elapsed_seconds:.4f}")
    return rows


def match_experiment(board_count=50):
    """Play every pair of players on the same boards, each going first once."""
    boards = random_boards(board_count)
    rows = []
    for first, second in itertools.combinations(PLAYERS, 2):
        wins = {first: 0, second: 0, None: 0}
        seconds = {first: 0.0, second: 0.0}
        moves = {first: 0, second: 0}
        for grid in boards:
            # Swap the order on each board, so moving first is not an advantage for one side.
            for order in ((first, second), (second, first)):
                players = [TimedPlayer(make_player(name)) for name in order]
                result = play(State(grid), *players, quiet=True)
                wins[None if result is None else result[1]] += 1
                for player in players:
                    seconds[player.name] += player.seconds
                    moves[player.name] += player.moves
        rows.append({"player_a": first, "player_b": second, "games": 2 * board_count,
                     "wins_a": wins[first], "wins_b": wins[second], "draws": wins[None],
                     "ms_per_move_a": round(1000 * seconds[first] / max(moves[first], 1), 2),
                     "ms_per_move_b": round(1000 * seconds[second] / max(moves[second], 1), 2)})
        print(f"{first} vs {second}: {wins[first]}-{wins[second]}, draws={wins[None]}")
    return rows


def save_rows(rows, path):
    """Write a list of dictionaries as a CSV file."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tester():
    """Check the experiment helpers on small, fast settings."""
    assert random_boards(3) == random_boards(3)
    assert all(10 <= sum(map(sum, grid)) <= 18 for grid in random_boards(5))
    rows = depth_experiment(max_depth=2)
    for minimax, alphabeta in zip(rows[::2], rows[1::2]):
        assert minimax["move"] == alphabeta["move"]
        assert alphabeta["nodes"] <= minimax["nodes"]
    random_player = make_player("Random")
    assert random_player.next_move(State(EXAMPLE_GRID)) in State(EXAMPLE_GRID).legal_moves()
    assert random_player.next_move(State([[0] * 5 for _ in range(5)])) is None
    print("Experiment tests passed.")


def main():
    """Run both experiments and save the results next to the classifier results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boards", type=int, default=50)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        tester()
        return
    args.results_dir.mkdir(parents=True, exist_ok=True)
    save_rows(match_experiment(args.boards), args.results_dir / "search_matches.csv")
    save_rows(depth_experiment(args.max_depth), args.results_dir / "search_depth.csv")


if __name__ == "__main__":
    main()
