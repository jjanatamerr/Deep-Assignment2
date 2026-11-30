import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path

from src.data_loader import (
    load_cifar10,
    prepare_knn_data,
    prepare_nn_data
)

from src.knn import KNNClassifier
from src.neural_network import CNNClassifier
from src.train import evaluate, DEVICE


def evaluate_knn(train_dataset, test_dataset, best_k):

    X_train, y_train = prepare_knn_data(train_dataset)
    X_test, y_test = prepare_knn_data(test_dataset)

    model = KNNClassifier(k=best_k)

    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    return accuracy


def evaluate_cnn(train_dataset, test_dataset):

    _, test_loader = prepare_nn_data(
        train_dataset,
        test_dataset
    )

    model = CNNClassifier().to(DEVICE)

    model.load_state_dict(
        torch.load(
            "results/cnn_model.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    criterion = nn.CrossEntropyLoss()

    _, accuracy = evaluate(
        model,
        test_loader,
        criterion
    )

    return accuracy


def plot_comparison(knn_accuracy, cnn_accuracy):

    models = ["k-NN", "CNN"]

    accuracies = [
        knn_accuracy * 100,
        cnn_accuracy * 100
    ]

    plt.figure(figsize=(7, 5))

    bars = plt.bar(
        models,
        accuracies,
        color=["steelblue", "seagreen"]
    )

    plt.bar_label(bars, fmt="%.2f%%")

    plt.ylabel("Test Accuracy (%)")
    plt.title("k-NN vs CNN")
    plt.ylim(0, 100)

    plt.tight_layout()
    plt.savefig("results/model_comparison.png")
    plt.show()


if __name__ == "__main__":

    Path("results").mkdir(exist_ok=True)

    train_dataset, test_dataset = load_cifar10()

    best_k = int(np.load("results/best_k.npy").item())

    print("Best k:", best_k)

    print("\nEvaluating k-NN...")

    knn_accuracy = evaluate_knn(
        train_dataset,
        test_dataset,
        best_k
    )

    print("\nEvaluating CNN...")

    cnn_accuracy = evaluate_cnn(
        train_dataset,
        test_dataset
    )

    print(f"\nk-NN Accuracy: {knn_accuracy * 100:.2f}%")
    print(f"CNN Accuracy: {cnn_accuracy * 100:.2f}%")

    plot_comparison(knn_accuracy, cnn_accuracy)