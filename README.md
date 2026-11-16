Run the game
Open a terminal in this folder and run:

python3.12 a3_game.py --human
You play first against the AI. The terminal shows the board and a map of the letters A–Y. Enter the letter of a cell with a counter to remove it. Enter Z to concede. An illegal move also gives the win to the other player.

To play against Monte Carlo Tree Search (MCTS), run:

python3.12 a3_game.py --mcts
The game numbers each successful counter removal. The final summary shows the total number of legal moves and how many seconds each player spent choosing moves, from the start of each turn's input or search until the choice was made. Concessions and illegal moves add to the player's time but do not add a move.

Both players start on 100 points. Before removing the counter, count its active neighbours, including diagonals. That count is the move's cost. If removing the counter increases the number of connected regions, the move also earns a 100-point bonus. When the board is empty, the higher score wins, and equal scores give a draw.

