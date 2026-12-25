# Iris Contextual Bandit

A small reinforcement-learning example built from scratch in Python. The agent chooses one of three Iris species for each flower and receives a reward of 1 for a correct choice, otherwise 0. This is a one-step contextual bandit, not a multi-step control problem.

## Run
Run `python main.py` from this folder using Python 3. No third-party packages are required. If Python is not on PATH, use the selected interpreter's full path.

On first run, UCI Iris is downloaded to `iris.data`; subsequent runs reuse it. The script saves `model.json` and `results.json`.

## Method and result
The script stratifies the split, fits scaling on training data only, trains an epsilon-greedy linear action-value model, and evaluates greedy actions on held-out data.

Observed run: 120 train / 30 test; mean reward 0.608 to 0.833; test accuracy 90.0% (27/30). This is one split, not a general guarantee.

Data source: UCI Machine Learning Repository, Iris, https://archive.ics.uci.edu/dataset/53/iris