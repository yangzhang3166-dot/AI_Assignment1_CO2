"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes a handwritten k-nearest neighbours classifier
for gesture classification

@author: CO2 (100564748, 100564746, 100564744, and 100564727)
@date:   25/11/2026
"""

import heapq
import math


class KNNClassifier:
    """Classify a sample by voting among its nearest training samples.

    ``p=1`` gives Manhattan distance and ``p=2`` gives Euclidean distance.
    ``weights='distance'`` gives closer neighbours a larger vote.
    Labels should be hashable and sortable, for example the letters A to Z.
    """

    _estimator_type = "classifier"

    def __init__(self, n_neighbors=5, p=2, weights="uniform"):
        self.n_neighbors = n_neighbors
        self.p = p
        self.weights = weights

    def get_params(self, deep=True):
        """Return the parameters used to construct this classifier."""
        return {
            "n_neighbors": self.n_neighbors,
            "p": self.p,
            "weights": self.weights,
        }

    def set_params(self, **params):
        """Set known parameters, allowing the same tuning loop as other models."""
        for name in params:
            if name not in self.get_params():
                raise ValueError(f"Unknown k-NN parameter: {name}")
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def _validate_parameters(self):
        """Reject settings that cannot define a nearest-neighbour vote."""
        if isinstance(self.n_neighbors, bool) or not isinstance(self.n_neighbors, int):
            raise ValueError("n_neighbors must be a positive integer.")
        if self.n_neighbors < 1:
            raise ValueError("n_neighbors must be a positive integer.")
        if isinstance(self.p, bool) or not isinstance(self.p, (int, float)):
            raise ValueError("p must be a finite positive number.")
        if not math.isfinite(self.p) or self.p <= 0:
            raise ValueError("p must be a finite positive number.")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'.")

    @staticmethod
    def _rows(X, expected_features=None):
        """Copy iterable rows into plain tuples and check their dimensions."""
        rows = []
        for row in X:
            try:
                values = tuple(float(value) for value in row)
            except (TypeError, ValueError) as error:
                raise ValueError("X must contain rows of numeric features.") from error
            if not values or any(not math.isfinite(value) for value in values):
                raise ValueError("Features must be nonempty and finite.")
            if expected_features is None:
                expected_features = len(values)
            if len(values) != expected_features:
                raise ValueError("Every row must have the same number of features.")
            rows.append(values)
        return rows

    def fit(self, X, y):
        """Store the training rows and labels; k-NN has no fitted coefficients."""
        self._validate_parameters()
        rows = self._rows(X)
        labels = list(y)
        if not rows or len(rows) != len(labels):
            raise ValueError("X and y must be nonempty and have the same length.")
        try:
            classes = sorted(set(labels))
        except TypeError as error:
            raise ValueError("Labels must be hashable and sortable.") from error
        self._X = rows
        self._y = labels
        self.classes_ = classes
        self.n_features_in_ = len(rows[0])
        self._class_indices = {label: index for index, label in enumerate(classes)}
        return self

    def _distance(self, a, b):
        """Calculate Minkowski distance, with fast standard-library special cases."""
        if self.p == 2:
            return math.dist(a, b)
        if self.p == 1:
            return sum(abs(x - y) for x, y in zip(a, b))
        differences = [abs(x - y) for x, y in zip(a, b)]
        scale = max(differences)
        if scale == 0:
            return 0.0
        # Scaling avoids taking a large coordinate difference to a large power.
        return scale * sum((value / scale) ** self.p for value in differences) ** (1 / self.p)

    def predict_proba(self, X):
        """Return vote proportions, with columns ordered as ``classes_``."""
        if not hasattr(self, "_X"):
            raise ValueError("Call fit before making predictions.")
        self._validate_parameters()
        if self.n_neighbors > len(self._X):
            raise ValueError("n_neighbors cannot exceed the number of training samples.")
        rows = self._rows(X, self.n_features_in_)
        probabilities = []
        for row in rows:
            # The row index breaks ties when neighbours are equally far away.
            distances = ((self._distance(row, sample), i) for i, sample in enumerate(self._X))
            neighbours = heapq.nsmallest(self.n_neighbors, distances)
            votes = [0.0] * len(self.classes_)
            exact_match = neighbours[0][0] == 0
            for distance, index in neighbours:
                if self.weights == "uniform":
                    weight = 1.0
                elif exact_match:
                    # When exact matches exist, other neighbours receive no vote.
                    weight = 1.0 if distance == 0 else 0.0
                else:
                    # Dividing by the nearest distance gives the same normalised
                    # vote as 1/distance and avoids enormous inverse weights.
                    weight = neighbours[0][0] / distance
                votes[self._class_indices[self._y[index]]] += weight
            total = sum(votes)
            probabilities.append([vote / total for vote in votes])
        return probabilities

    def predict(self, X):
        """Return the label with the largest vote; alphabetical order breaks ties."""
        return [
            self.classes_[max(range(len(votes)), key=votes.__getitem__)]
            for votes in self.predict_proba(X)
        ]

    def score(self, X, y):
        """Return accuracy, so evaluation can use the same interface for all models."""
        predictions = self.predict(X)
        labels = list(y)
        if not labels or len(labels) != len(predictions):
            raise ValueError("Predictions and y must be nonempty and have the same length.")
        return sum(prediction == label for prediction, label in zip(predictions, labels)) / len(labels)


def tester():
    """Check distances, voting, parameter handling and invalid inputs."""
    X = [[0, 0], [0, 1], [5, 5], [5, 6], [10, 0], [10, 1]]
    y = ["A", "A", "B", "B", "C", "C"]
    for p in (1, 2, 3):
        model = KNNClassifier(n_neighbors=1, p=p).fit(X, y)
        assert model.predict([[0, 0.2], [5, 5.2], [10, 0.2]]) == ["A", "B", "C"]
        assert model.score(X, y) == 1.0
    tied = KNNClassifier(n_neighbors=2).fit([[0], [2]], ["B", "A"])
    assert tied.predict([[1]]) == ["A"]
    weighted = KNNClassifier(n_neighbors=3, weights="distance")
    weighted.fit([[0], [0], [1]], ["A", "B", "B"])
    assert weighted.predict_proba([[0]]) == [[0.5, 0.5]]
    assert weighted.predict([[0]]) == ["A"]
    assert weighted.predict([[0.9]]) == ["B"]
    assert math.isclose(sum(weighted.predict_proba([[0.5]])[0]), 1.0)
    assert weighted.set_params(n_neighbors=1) is weighted
    assert weighted.get_params()["n_neighbors"] == 1
    assert weighted.predict([]) == []

    invalid_actions = [
        lambda: KNNClassifier(n_neighbors=0).fit(X, y),
        lambda: KNNClassifier(p=0).fit(X, y),
        lambda: KNNClassifier(weights="other").fit(X, y),
        lambda: KNNClassifier().fit([], []),
        lambda: KNNClassifier().fit([[0], [1, 2]], ["A", "B"]),
        lambda: KNNClassifier().fit([[float("nan")]], ["A"]),
        lambda: KNNClassifier().predict([[0]]),
        lambda: KNNClassifier(n_neighbors=3).fit([[0]], ["A"]).predict([[0]]),
        lambda: weighted.predict([[1, 2]]),
        lambda: weighted.set_params(unknown=1),
    ]
    for action in invalid_actions:
        try:
            action()
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid input was accepted.")
    print("k-NN tests passed.")


if __name__ == "__main__":
    tester()
