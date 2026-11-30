import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path

from src.data_loader import load_cifar10, prepare_nn_data
from src.neural_network import CNNClassifier


EPOCHS = 10
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def train_one_epoch(model, train_loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


def evaluate(model, test_loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    return running_loss / total, correct / total


def train_model(model, train_loader, epochs=EPOCHS):

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "train_accuracy": []
    }

    for epoch in range(epochs):

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)

        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Loss: {train_loss:.4f} | "
            f"Accuracy: {train_acc * 100:.2f}%"
        )

    return history


def plot_training_history(history):

    Path("results").mkdir(exist_ok=True)

    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"])
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_accuracy"])
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training Accuracy")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("results/cnn_training_history.png")
    plt.show()


if __name__ == "__main__":

    torch.manual_seed(42)

    print("Using device:", DEVICE)

    train_dataset, test_dataset = load_cifar10()

    train_loader, test_loader = prepare_nn_data(
        train_dataset,
        test_dataset
    )

    model = CNNClassifier()

    history = train_model(model, train_loader)

    criterion = nn.CrossEntropyLoss()

    test_loss, test_accuracy = evaluate(
        model,
        test_loader,
        criterion
    )

    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    Path("results").mkdir(exist_ok=True)

    torch.save(
        model.state_dict(),
        "results/cnn_model.pth"
    )

    print("Model saved successfully!")

    plot_training_history(history)