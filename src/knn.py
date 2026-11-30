import numpy as np


class KNNClassifier:

    def __init__(self, k=3):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def compute_distances(self, X):
        test_squared = np.sum(X ** 2, axis=1, keepdims=True)

        train_squared = np.sum(
            self.X_train ** 2, axis=1
        )

        cross_term = X @ self.X_train.T

        distances_squared = (
            test_squared + train_squared - 2 * cross_term
        )

        distances_squared = np.maximum(distances_squared, 0)

        return np.sqrt(distances_squared)

    def predict(self, X, batch_size=128):
        predictions = []

        for start in range(0, len(X), batch_size):

            batch = X[start:start + batch_size]

            distances = self.compute_distances(batch)

            nearest_indices = np.argsort(
                distances, axis=1
            )[:, :self.k]

            nearest_labels = self.y_train[nearest_indices]

            for labels in nearest_labels:
                prediction = np.argmax(np.bincount(labels))
                predictions.append(prediction)

        return np.array(predictions)

    def score(self, X, y):
        predictions = self.predict(X)

        return np.mean(predictions == y)

if __name__ == "__main__":

    X_train = np.array([
        [1, 1],
        [2, 2],
        [3, 3],
        [8, 8],
        [9, 9],
        [10, 10]
    ])

    y_train = np.array([0, 0, 0, 1, 1, 1])

    X_test = np.array([
        [2, 3],
        [9, 8]
    ])

    y_test = np.array([0, 1])

    model = KNNClassifier(k=3)

    model.fit(X_train, y_train)

    print("Predictions:", model.predict(X_test))
    print("Accuracy:", model.score(X_test, y_test))