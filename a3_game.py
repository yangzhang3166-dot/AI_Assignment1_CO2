# Group number: CO2
# Student ID:

"""Run a Hinger game between human or automated players."""

import argparse
from time import perf_counter

from a1_state import State
from a2_agent import Agent


class _MCTSAgent(Agent):
    """Use MCTS by default when selected as the human player's opponent."""

    def next_move(self, state, mode="mcts"):
        return super().next_move(state, mode)


def play(state, agentA, agentB):
    """Play on state and return (winning_score, winner_name), or None for a draw.

    Pass None for either agent to let a human take that player's turns.
    The game updates the supplied state as counters are removed.
    """
    players = [agentA, agentB]
    names = ["Human A", "Human B"]
    for index in range(2):
        if players[index] is not None:
            names[index] = players[index].name

    if agentA is None or agentB is None:
        print("Move letters (Z to concede):")
        print("A B C D E")
        print("F G H I J")
        print("K L M N O")
        print("P Q R S T")
        print("U V W X Y")

    scores = [100, 100]
    total_times = [0.0, 0.0]
    move_count = 0
    current = 0
    winner = None

    while state.legal_moves():
        opponent = 1 - current
        player = players[current]
        print()
        print(state)
        print(f"{names[current]}'s turn. Current score: {scores[current]}")

        turn_start = perf_counter()
        if player is None:
            move = input("Enter a move (A-Y or Z): ").strip().upper()
        else:
            move = player.next_move(state)
        total_times[current] += perf_counter() - turn_start

        if move == "Z":
            print(f"{names[current]} conceded.")
            winner = opponent
            break

        score_change = state.move_score(move)
        if score_change is None:
            print(f"{names[current]} made an illegal move: {move!r}.")
            winner = opponent
            break

        # The score is calculated on the board before removing the counter.
        state.move(move)
        scores[current] += score_change
        move_count += 1
        print(f"Move {move_count}: {names[current]} played {move}. "
              f"Score change: {score_change:+d}.")
        current = opponent

    # A concession or illegal move decides the winner regardless of scores.
    if winner is None:
        if scores[0] > scores[1]:
            winner = 0
        elif scores[1] > scores[0]:
            winner = 1

    print()
    print("Final board:")
    print(state)
    print(f"Total legal moves: {move_count}")
    for index in range(2):
        print(f"{names[index]}: {scores[index]} points, "
              f"{total_times[index]:.3f} seconds spent choosing moves.")

    if winner is None:
        print("The game is a draw.")
        return None

    print(f"Winner: {names[winner]}")
    return scores[winner], names[winner]


def tester():
    """Check scoring, draws, illegal moves and concessions."""

    class FixedMoveAgent:
        """Return one chosen action to exercise a game rule."""

        def __init__(self, name, move):
            self.name = name
            self.move = move

        def next_move(self, state):
            return self.move

    line_grid = [
        [1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ]
    draw_grid = [
        [1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1],
    ]
    player_a = Agent("Agent A")
    player_b = Agent("Agent B")

    print("Test: taking B splits the line and earns 100 - 2 points.")
    result = play(State(line_grid), player_a, player_b)
    assert result == (198, "Agent A")

    print("\nTest: neither isolated counter costs points.")
    result = play(State(draw_grid), player_a, player_b)
    assert result is None

    print("\nTest: choosing an empty cell loses immediately.")
    bad_player = FixedMoveAgent("Invalid player", "Y")
    result = play(State(line_grid), bad_player, player_b)
    assert result == (100, "Agent B")

    print("\nTest: Z concedes the game.")
    conceding_player = FixedMoveAgent("Conceding player", "Z")
    result = play(State(line_grid), conceding_player, player_b)
    assert result == (100, "Agent B")

    print("\nAll game tests passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Hinger tests or play Hinger.")
    parser.add_argument("--human", action="store_true", help="Play against the AI.")
    parser.add_argument("--mcts", action="store_true", help="Play against MCTS.")
    arguments = parser.parse_args()

    if arguments.human or arguments.mcts:
        starting_grid = []
        for row in range(5):
            starting_grid.append([1, 1, 1, 1, 1])

        if arguments.mcts:
            opponent = _MCTSAgent()
            print("AI strategy: Monte Carlo Tree Search (MCTS)")
        else:
            opponent = Agent()
            print("AI strategy: Alpha-Beta pruning")

        play(State(starting_grid), None, opponent)
    else:
        tester()
