import numpy as np
import torch
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image

from src.data_loader import (
    load_cifar10,
    prepare_knn_data,
    get_transform,
    CLASSES
)

from src.knn import KNNClassifier
from src.neural_network import CNNClassifier
from src.train import DEVICE


def load_knn_model():

    train_dataset, _ = load_cifar10()

    X_train, y_train = prepare_knn_data(train_dataset)

    best_k = int(np.load("results/best_k.npy").item())

    model = KNNClassifier(k=best_k)

    model.fit(X_train, y_train)

    return model


def load_cnn_model():

    model = CNNClassifier().to(DEVICE)

    model.load_state_dict(
        torch.load(
            "results/cnn_model.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    return model


def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")

    transform = get_transform()

    tensor = transform(image)

    return image, tensor


def predict_knn(model, tensor):

    X = tensor.numpy().reshape(1, -1)

    prediction = model.predict(X)[0]

    return CLASSES[prediction]


def predict_cnn(model, tensor):

    X = tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        scores = model(X)

        prediction = scores.argmax(dim=1).item()

    return CLASSES[prediction]


def test_images(knn_model, cnn_model, image_folder):

    image_paths = sorted([
        path for path in Path(image_folder).iterdir()
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    if not image_paths:
        print("No images found!")
        return

    fig, axes = plt.subplots(
        1,
        len(image_paths),
        figsize=(4 * len(image_paths), 4),
        squeeze=False
    )

    knn_correct = 0
    cnn_correct = 0
    total = 0

    for ax, path in zip(axes[0], image_paths):

        image, tensor = preprocess_image(path)

        knn_prediction = predict_knn(knn_model, tensor)

        cnn_prediction = predict_cnn(cnn_model, tensor)

        actual_class = path.stem.lower()

        if actual_class in CLASSES:

            knn_correct += int(knn_prediction == actual_class)
            cnn_correct += int(cnn_prediction == actual_class)

            total += 1

        print(f"\nImage: {path.name}")
        print(f"Actual: {actual_class}")
        print(f"k-NN: {knn_prediction}")
        print(f"CNN: {cnn_prediction}")

        ax.imshow(image)

        ax.set_title(
            f"Actual: {actual_class}\n"
            f"k-NN: {knn_prediction}\n"
            f"CNN: {cnn_prediction}"
        )

        ax.axis("off")

    if total > 0:

        print("\nInternet Image Accuracy:")

        print(f"k-NN: {knn_correct / total * 100:.2f}%")
        print(f"CNN: {cnn_correct / total * 100:.2f}%")

    plt.tight_layout()

    Path("results").mkdir(exist_ok=True)

    plt.savefig("results/internet_predictions.png")

    plt.show()


if __name__ == "__main__":

    print("Loading k-NN model...")
    knn_model = load_knn_model()

    print("Loading CNN model...")
    cnn_model = load_cnn_model()

    test_images(
        knn_model,
        cnn_model,
        "images"
    )