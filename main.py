"""A contextual-bandit RL demo on the UCI Iris dataset."""

import csv
import json
import math
import random
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "iris.data"
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
LABELS = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
SEED = 42

def load_data():
    """Download once, then parse and validate the local CSV."""
    if not DATA.exists():
        print("Downloading Iris data from UCI...")
        with urlopen(URL, timeout=30) as response:
            DATA.write_bytes(response.read())
    rows = []
    for row in csv.reader(DATA.read_text(encoding="utf-8").splitlines()):
        if not row:
            continue
        if len(row) != 5 or row[4] not in LABELS:
            raise ValueError("Unexpected Iris data row: " + repr(row))
        rows.append(([float(v) for v in row[:4]], LABELS.index(row[4])))
    if len(rows) != 150:
        raise ValueError(f"Expected 150 rows, got {len(rows)}")
    return rows

def split(rows, rng):
    """Stratified 80/20 split: 40 train and 10 test per class."""
    train, test = [], []
    for label in range(3):
        group = [r for r in rows if r[1] == label]
        rng.shuffle(group)
        train.extend(group[:40])
        test.extend(group[40:])
    return train, test

def fit_scaler(train):
    """Fit scaling parameters on training data only."""
    means = [sum(x[j] for x, _ in train) / len(train) for j in range(4)]
    stds = []
    for j in range(4):
        var = sum((x[j] - means[j]) ** 2 for x, _ in train) / len(train)
        stds.append(math.sqrt(var) or 1.0)
    return means, stds

def transform(x, means, stds):
    """Standardize four features and prepend a bias feature."""
    return [1.0] + [(x[j] - means[j]) / stds[j] for j in range(4)]

def values(weights, x):
    return [sum(a * b for a, b in zip(w, x)) for w in weights]

def train_agent(train, rng, epochs=60, alpha=0.05):
    """Epsilon-greedy contextual bandit with linear reward estimates."""
    weights = [[0.0] * 5 for _ in range(3)]
    history = []
    for epoch in range(epochs):
        rng.shuffle(train)
        epsilon = max(0.05, 0.3 * (1 - epoch / epochs))
        total = 0
        for x, label in train:
            q = values(weights, x)
            action = max(range(3), key=q.__getitem__)
            if rng.random() < epsilon:
                action = rng.randrange(3)
            reward = int(action == label)
            error = reward - q[action]
            for j in range(5):
                weights[action][j] += alpha * error * x[j]
            total += reward
        history.append(total / len(train))
    return weights, history

def main():
    rng = random.Random(SEED)
    train, test = split(load_data(), rng)
    means, stds = fit_scaler(train)
    train = [(transform(x, means, stds), y) for x, y in train]
    test = [(transform(x, means, stds), y) for x, y in test]
    weights, history = train_agent(train, rng)
    matrix = [[0] * 3 for _ in range(3)]
    for x, label in test:
        q = values(weights, x)
        action = max(range(3), key=q.__getitem__)
        matrix[label][action] += 1
    correct = sum(matrix[i][i] for i in range(3))
    accuracy = correct / len(test)
    print(f"Train: {len(train)}; test: {len(test)}")
    print(f"Mean reward, first/last epoch: {history[0]:.3f} / {history[-1]:.3f}")
    print(f"Test accuracy: {accuracy:.1%} ({correct}/{len(test)})")
    print("Confusion matrix (rows: true; columns: predicted):")
    for name, row in zip(LABELS, matrix):
        print(name, row)
    model = {"labels": LABELS, "means": means, "stds": stds, "weights": weights}
    (ROOT / "model.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    results = {"seed": SEED, "accuracy": accuracy, "confusion_matrix": matrix}
    results["mean_training_reward"] = history
    (ROOT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
    