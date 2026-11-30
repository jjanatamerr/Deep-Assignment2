import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold

from src.knn import KNNClassifier


def cross_validate(X, y, k_values, num_folds=5):

    kfold = StratifiedKFold(
        n_splits=num_folds,
        shuffle=True,
        random_state=42
    )

    results = {k: [] for k in k_values}

    for fold, (train_indices, val_indices) in enumerate(
        kfold.split(X, y)
    ):
        X_train = X[train_indices]
        y_train = y[train_indices]

        X_val = X[val_indices]
        y_val = y[val_indices]

        print(f"\nFold {fold + 1}/{num_folds}")

        model = KNNClassifier()
        model.fit(X_train, y_train)

        for k in k_values:

            model.k = k

            accuracy = model.score(X_val, y_val)

            results[k].append(accuracy)

            print(f"k = {k}, Accuracy = {accuracy:.4f}")

    mean_accuracies = {
        k: np.mean(results[k])
        for k in k_values
    }

    best_k = max(mean_accuracies, key=mean_accuracies.get)

    return best_k, results


def plot_cv_results(results):

    k_values = sorted(results.keys())

    means = [np.mean(results[k]) for k in k_values]
    stds = [np.std(results[k]) for k in k_values]

    plt.figure(figsize=(8, 5))

    plt.errorbar(
        k_values,
        means,
        yerr=stds,
        marker="o",
        capsize=5
    )

    plt.xlabel("Value of k")
    plt.ylabel("Validation Accuracy")
    plt.title("k-NN Cross-Validation")
    plt.xticks(k_values)
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("results/knn_cross_validation.png")
    plt.show()

if __name__ == "__main__":

    from src.data_loader import (
        load_cifar10,
        prepare_knn_data
    )

    train_dataset, _ = load_cifar10()

    X_train, y_train = prepare_knn_data(train_dataset)

    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(X_train),
        size=5000,
        replace=False
    )

    X_train = X_train[indices]
    y_train = y_train[indices]

    k_values = [1, 3, 5, 7, 9, 11]

    best_k, results = cross_validate(
        X_train,
        y_train,
        k_values
    )

    print("\nAverage validation accuracies:")

    for k in k_values:
        print(f"k = {k}: {np.mean(results[k]):.4f}")

    print(f"\nBest k: {best_k}")
    np.save("results/best_k.npy", best_k)
    plot_cv_results(results)