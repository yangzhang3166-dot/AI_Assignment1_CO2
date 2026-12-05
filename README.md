# Hinger with Hand Gesture Control

**Artificial Intelligence · Coursework 001 · Group CO2**
author: 100564748, 100564746, 100564744, and 100564727

Hinger is a two-player game played on a 5 × 5 board. Players take turns removing counters to score points. You can play from the terminal or use hand gestures from a photograph or webcam snapshot to play against the AI. The project compares three game search methods and three classifiers for recognising letters A–Z.

[GitHub repository](https://github.com/yangzhang3166-dot/AI_Assignment1_CO2)

## Setup

From the project directory, create a virtual environment with Python 3.12.

```bash
python3.12 -m venv .venv
```

On macOS or Linux, activate it with `source .venv/bin/activate`. On Windows PowerShell, run `py -3.12 -m venv .venv` to create it and `.venv\Scripts\Activate.ps1` to activate it.

```bash
python -m pip install -r requirements.txt
```

The terminal game, search experiments and standalone k-NN tests use only the Python standard library. Install the dependencies for landmark extraction, classifier training and gesture play.

## Play Hinger

| Command | Game mode |
| --- | --- |
| `python a3_game.py` | Two alpha-beta agents on the coursework example board |
| `python a3_game.py --human A --mode alphabeta` | Human player A against the AI |
| `python a3_game.py --human both --full-board` | Two keyboard players on a board with all 25 counters |
| `python a3_game.py --mode minimax --depth 3` | Two Minimax agents at depth 3 |
| `python a3_game.py --mode mcts` | Two Monte Carlo Tree Search agents |

The letters **A–Y** label the board cells from left to right, top to bottom. Both players start with 100 points. Removing a counter costs one point for each occupied neighbour, including diagonal neighbours. A counter is a *hinger* if removing it increases the number of connected regions. That move earns a 100-point bonus. Enter **Z** to surrender. In the terminal game, an illegal move also loses immediately. When the board is empty, the higher score wins and equal scores produce a draw.

### Play with hand gestures

Gesture mode uses `models/hand_landmarker.task` and `models/best_model.pkl`. If you need to generate the classifier, follow the training steps below. The gesture game starts on a full board against an alpha-beta agent.

```bash
python a3_advGame.py --source image
python a3_advGame.py --source camera
```

- **Image mode.** Enter the path to a hand gesture photograph.
- **Camera mode.** Place your right hand inside the square in the preview and press Space or Enter. The game resizes the unmirrored crop to 256 × 256 pixels. Use `--camera 1` to select the next camera device if needed.
- **Confirm the move.** The game shows the predicted letter before playing it. You can retry if the detector misses your hand or the predicted cell is empty. A prediction of **Z** or the `:quit` command at the terminal prompt requires explicit confirmation to resign.

The classifier uses a single frame. For the ASL letters J and Z, it learns the static poses in the dataset. Their motion trajectories are outside the scope of this implementation.

## Prepare the data and train the classifier

Put centred, cropped 256 × 256 JPEG photographs in `data/train/<LETTER>/` and `data/test/<LETTER>/`. Use uppercase letters A–Z and the filename format `<student_id>_<LETTER>_<example_number>.jpg`. The example number is a positive integer and must be unique within each student, letter and split. After cleaning, training requires at least five examples per letter and the test set requires at least one per letter. The same participant may contribute different photographs to both splits.

```bash
python landmark_extraction.py --check-only
python landmark_extraction.py
python training_and_optimisation.py
```

If `models/hand_landmarker.task` is missing, use `python landmark_extraction.py --download-model` in place of the regular extraction command to download the detector and extract the features. This step needs an internet connection. When you change the photographs, rerun extraction and training.

1. **Extract landmarks.** MediaPipe records 21 hand landmarks with x, y and z coordinates, producing 63 values per image in `data/features.csv`. Filenames provide labels and help trace samples. The classifier receives numerical features from the hand landmarks.
2. **Clean and transform the data.** The training script removes unusable detections, invalid values, geometry outliers and duplicates within each split. It rejects identical images or usable landmark vectors shared across train and test. It centres each hand at the wrist and scales it by the distance to the farthest landmark. Five wrist-to-fingertip distances and four distances between adjacent fingertips bring the total to 72 features.
3. **Tune on the training split.** Stratified five-fold cross-validation uses seed 42. Each fold fits its own `StandardScaler` on its training portion. The script compares the default settings and the candidate settings on the same folds.
4. **Fit and evaluate.** The script refits each classifier on the full cleaned training split and saves the model with the highest cross-validation macro F1 as `models/best_model.pkl`. It evaluates the three fitted classifiers on the fixed test split and reports accuracy, macro recall and macro F1.

| Classifier | Parameters tested |
| --- | --- |
| k-nearest neighbours (k-NN) | 3, 5 or 7 neighbours with Minkowski distance `p=1` or `p=2` |
| Decision tree | Gini or entropy with maximum depth `None`, 5 or 10 |
| Multilayer perceptron (MLP) | One hidden layer of 32, 64 or 100 units with ReLU or tanh activation |

### Recorded results

The saved run used 1,034 training images and 303 test images after cleaning. The MLP was selected by cross-validation macro F1 and achieved 86.47% accuracy on the test split.

| Classifier | Best CV macro F1 | Test accuracy | Test macro recall | Test macro F1 |
| --- | ---: | ---: | ---: | ---: |
| k-NN | 97.11% | 76.90% | 76.98% | 76.52% |
| Decision tree | 93.48% | 78.88% | 78.97% | 77.93% |
| MLP | 98.15% | 86.47% | 86.44% | 86.36% |

The training logs include MLP convergence warnings. The results folder also contains per-letter reports, confusion matrices, per-image predictions and a record of excluded samples. [Model comparison](results/model_comparison.csv) · [Run summary](results/run_summary.json) · [Data split manifest](results/split_manifest.csv)

## Project files

| File | Purpose |
| --- | --- |
| [`a1_state.py`](a1_state.py) | Board representation, legal moves, connected regions and scoring |
| [`a2_agent.py`](a2_agent.py) | Minimax, alpha-beta pruning and Monte Carlo Tree Search |
| [`a3_game.py`](a3_game.py) | Terminal game and shared game loop |
| [`a3_advGame.py`](a3_advGame.py) | Image and webcam input, gesture prediction and move confirmation |
| [`landmark_extraction.py`](landmark_extraction.py) | Image validation and MediaPipe landmark extraction |
| [`preprocessing.py`](preprocessing.py) | Data cleaning, feature engineering, scaling and model persistence |
| [`knn.py`](knn.py) | k-NN classifier implemented using the Python standard library |
| [`training_and_optimisation.py`](training_and_optimisation.py) | Hyperparameter selection, model training and evaluation |
| [`search_experiments.py`](search_experiments.py) | Search depth and head-to-head match experiments |

## Tests and search experiments

```bash
python a1_state.py
python a2_agent.py
python a3_game.py --test
python knn.py
python search_experiments.py --test
```

Run `python search_experiments.py` to regenerate `search_depth.csv` and `search_matches.csv` in `results/`. At depth 3 on the example board, Minimax and alpha-beta chose **M** with the same evaluation. Minimax visited 1,112 nodes and alpha-beta visited 140. [Recorded search results](results/search_depth.csv)

## AI Usage Declaration

This project follows the course's AMBER policy. We used AI only for programming help, debugging and learning support.
The group reviewed and tested all AI output.

Tool: Claude (Anthropic), Claude Opus 5.5

1. Learning support: Summarised the assignment specification and organised the submission checklist. 

2. Learning support: Explained the principles of minimax and alpha-beta pruning. 

3. Programming help: Generated a first draft of the plotting code for result figures such as the confusion matrix, which the group then modified. Files involved: training_and_optimisation.py.

4. Debugging: Helped find the cause of code errors, which the group then fixed.



