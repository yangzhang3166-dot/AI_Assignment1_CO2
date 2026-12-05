"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Agent strategies: Minimax, Alpha-Beta pruning, and Monte Carlo Tree Search

@author: CO2 (100564748, 100564746, 100564744, and 100564727)
@date:   25/11/2026
"""

import math
import random
import time

from a1_state import EXAMPLE_GRID, State


class _Node:

    def __init__(self, state, turn=1, difference=0, parent=None, move=None):
        self.state = state
        self.turn = turn
        self.difference = difference
        self.parent = parent
        self.move = move
        self.untried = state.legal_moves()
        self.children = []
        self.visits = 0
        self.total = 0.0


class Agent:
    def __init__(self, name="CO2", depth=3):
        if not isinstance(name, str) or not name:
            raise ValueError("An agent needs a non-empty name.")
        if type(depth) is not int or depth < 1:
            raise ValueError("Search depth must be a positive integer.")
        self.name = name
        self.modes = ["minimax", "alphabeta", "mcts"]
        self.depth = depth
        self.mode = "alphabeta"
        self.mcts_iterations = 200
        self.seed = 42
        self.nodes_visited = 0
        self.elapsed_seconds = 0.0
        self.last_value = None

    def __str__(self):
        return f"{self.name} ({self.mode}, depth={self.depth})"

    @staticmethod
    def _children(state):
        children = []
        for letter in state.legal_moves():
            child = state.copy()
            cost, bonus = child.move(letter)
            children.append((letter, child, bonus - cost))
        # Try moves with a higher immediate gain first. Break ties alphabetically.
        children.sort(key=lambda item: (-item[2], item[0]))
        return children

    def _search(self, state, depth, turn, difference, alpha, beta, pruning):
        self.nodes_visited += 1
        # At the depth limit or the end of the game, return the current score difference.
        if depth == 0 or not state.legal_moves():
            return difference
        value = -math.inf if turn == 1 else math.inf
        for _, child, reward in self._children(state):
            # Add our gain and subtract the opponent's gain to keep the score from our point of view.
            result = self._search(child, depth - 1, -turn,
                                  difference + turn * reward,
                                  alpha, beta, pruning)
            # We choose the highest score difference. The opponent chooses the lowest.
            if turn == 1:
                value = max(value, result)
                alpha = max(alpha, value)
            else:
                value = min(value, result)
                beta = min(beta, value)
            # Stop when the remaining moves cannot improve the choice at an earlier node.
            if pruning and alpha >= beta:
                break
        return value

    def next_move(self, state, mode="alphabeta"):

        if mode not in self.modes:
            raise ValueError(f"Choose a strategy from {self.modes}.")
        self.nodes_visited = 0
        self.last_value = None
        started = time.perf_counter()
        if not state.legal_moves():
            self.elapsed_seconds = time.perf_counter() - started
            return None
        if mode == "mcts":
            best_move = self._mcts(state)
        else:
            best_move, best_value = None, -math.inf
            alpha = -math.inf
            self.nodes_visited = 1
            for letter, child, reward in self._children(state):
                value = self._search(child, self.depth - 1, -1, reward,
                                     alpha, math.inf, mode == "alphabeta")
                if value > best_value:
                    best_move, best_value = letter, value
                alpha = max(alpha, best_value)
            self.last_value = best_value
        self.elapsed_seconds = time.perf_counter() - started
        return best_move

    def _mcts(self, state):

        if type(self.mcts_iterations) is not int or self.mcts_iterations < 1:
            raise ValueError("mcts_iterations must be a positive integer.")
        rng = random.Random(self.seed)
        root = _Node(state.copy())
        for _ in range(self.mcts_iterations):
            node = root

            # Selection: balance the average score for the player to move with exploration of less visited moves.
            while not node.untried and node.children:
                node = max(
                    node.children,
                    key=lambda child: (
                        child.parent.turn * child.total / child.visits
                        + math.sqrt(2 * math.log(child.parent.visits) / child.visits)
                    ),
                )

            # Expansion: pick one untried move and add its child to the tree.
            if node.untried:
                letter = rng.choice(node.untried)
                node.untried.remove(letter)
                child_state = node.state.copy()
                cost, bonus = child_state.move(letter)
                child = _Node(child_state, -node.turn,
                              node.difference + node.turn * (bonus - cost),
                              node, letter)
                node.children.append(child)
                node = child

            # Simulation: play random moves on a copy until the game ends.
            rollout = node.state.copy()
            difference, turn = node.difference, node.turn
            moves = rollout.legal_moves()
            while moves:
                letter = rng.choice(moves)
                cost, bonus = rollout.move(letter)
                difference += turn * (bonus - cost)
                turn = -turn
                moves = rollout.legal_moves()

            result = difference / 1000.0

            # Backpropagation: pass the scaled result back to the root and count one visit at each node.
            while node is not None:
                node.visits += 1
                node.total += result
                node = node.parent
            self.nodes_visited += 1
        # Choose the most visited move. If visits are tied, choose the higher average score.
        best = max(root.children,
                   key=lambda child: (child.visits, child.total / child.visits))
        self.last_value = 1000.0 * best.total / best.visits
        return best.move


def tester():

    state = State(EXAMPLE_GRID)
    agent = Agent("Test agent", depth=3)
    results = {}
    for mode in agent.modes:
        letter = agent.next_move(state, mode)
        assert letter in state.legal_moves()
        results[mode] = (letter, agent.last_value, agent.nodes_visited)
        print(f"{mode:10s}: move={letter}, value={agent.last_value:.2f}, "
              f"nodes={agent.nodes_visited}, seconds={agent.elapsed_seconds:.4f}")
    assert results["minimax"][:2] == results["alphabeta"][:2]
    assert results["alphabeta"][2] <= results["minimax"][2]
    assert state.grid == EXAMPLE_GRID
    empty = State([[0] * 5 for _ in range(5)])
    assert all(agent.next_move(empty, mode) is None for mode in agent.modes)
    single = State([[int(r == c == 0) for c in range(5)] for r in range(5)])
    assert all(agent.next_move(single, mode) == "A" for mode in agent.modes)
    bridge = State([[int((r, c) in {(0, 0), (1, 1), (2, 2)})
                     for c in range(5)] for r in range(5)])
    assert agent.next_move(bridge, "minimax") == "G"
    assert agent.next_move(bridge, "alphabeta") == "G"
    print("Agent tests passed.")


if __name__ == "__main__":
    tester()
