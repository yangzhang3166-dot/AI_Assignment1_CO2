"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Game loop for human and AI players

@author: CO2 (100564748, 100564746, 100564744, and 100564727)
@date:   04/12/2026
"""

import argparse
import time

from a1_state import EXAMPLE_GRID, State
from a2_agent import Agent


def print_board(state):
    for r in range(5):
        print(" ".join(chr(ord("A") + 5 * r + c) if state.grid[r][c] else "."
                       for c in range(5)))


def play(state, agentA, agentB, human_move=None, quiet=False):
    board = state.copy()
    players = [agentA, agentB]
    names = [player.name if player is not None else f"Human {'AB'[i]}"
             for i, player in enumerate(players)]
    scores = [100, 100]
    seconds = [0.0, 0.0]
    history = []
    turn = 0

    def announce(winner, reason):
        if not quiet:
            print(reason)
            print(f"Scores: {names[0]}={scores[0]}, {names[1]}={scores[1]}")
            print(f"Moves played: {len(history)}; history: {''.join(history) or '(none)'}")
            print(f"Time used: A={seconds[0]:.2f}s, B={seconds[1]:.2f}s")
            print("Draw." if winner is None else f"Winner: {names[winner]}")
        return None if winner is None else (scores[winner], names[winner])

    while board.legal_moves():
        if not quiet:
            print(f"\n{names[turn]}'s turn. Scores: A={scores[0]}, B={scores[1]}")
            print_board(board)
        started = time.perf_counter()
        player = players[turn]
        if player is None:
            letter = (human_move(board.copy()) if human_move is not None
                      else input("Move A-Y, or Z to surrender: ").strip().upper())
        else:
            letter = player.next_move(board.copy(), player.mode)
        seconds[turn] += time.perf_counter() - started
        if letter == "Z":
            history.append(letter)
            return announce(1 - turn, f"{names[turn]} played Z and surrendered.")
        try:
            cost, bonus = board.move(letter)
        except ValueError as error:
            return announce(1 - turn, f"Illegal move {letter!r}: {error}")
        history.append(letter)
        scores[turn] += bonus - cost
        if not quiet:
            print(f"{names[turn]} played {letter}: cost={cost}, bonus={bonus}")
        turn = 1 - turn

    winner = None if scores[0] == scores[1] else (0 if scores[0] > scores[1] else 1)
    return announce(winner, "All counters have been removed.")


def tester():
    class FixedAgent(Agent):
        def __init__(self, name, moves):
            super().__init__(name)
            self.moves = iter(moves)

        def next_move(self, state, mode="alphabeta"):
            return next(self.moves)

    empty = State([[0] * 5 for _ in range(5)])
    assert play(empty, Agent("A"), Agent("B"), quiet=True) is None
    isolated = State([[int((r, c) in {(0, 0), (4, 4)})
                       for c in range(5)] for r in range(5)])
    assert play(isolated, FixedAgent("A", ["A"]),
                FixedAgent("B", ["Y"]), quiet=True) is None
    adjacent = State([[int(r == 0 and c in (0, 1))
                      for c in range(5)] for r in range(5)])
    assert play(adjacent, FixedAgent("A", ["A"]),
                FixedAgent("B", ["B"]), quiet=True) == (100, "B")
    bridge = State([[int((r, c) in {(0, 0), (1, 1), (2, 2)})
                     for c in range(5)] for r in range(5)])
    assert play(bridge, FixedAgent("A", ["G", "M"]),
                FixedAgent("B", ["A"]), quiet=True) == (198, "A")
    for invalid in ("Z", "C", "AA", None):
        assert play(adjacent, FixedAgent("A", [invalid]),
                    Agent("B"), quiet=True) == (100, "B")
    assert play(adjacent, None, Agent("B"), human_move=lambda state: "Z",
                quiet=True) == (100, "B")
    assert adjacent.grid[0][:2] == [1, 1]
    print("Game tests passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["minimax", "alphabeta", "mcts"],
                        default="alphabeta")
    parser.add_argument("--human", choices=["none", "A", "B", "both"],
                        default="none")
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--full-board", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        tester()
        return
    players = [Agent("Agent A", args.depth), Agent("Agent B", args.depth)]
    for player in players:
        player.mode = args.mode
    if args.human in ("A", "both"):
        players[0] = None
    if args.human in ("B", "both"):
        players[1] = None
    grid = [[1] * 5 for _ in range(5)] if args.full_board else EXAMPLE_GRID
    play(State(grid), *players)


if __name__ == "__main__":
    main()
