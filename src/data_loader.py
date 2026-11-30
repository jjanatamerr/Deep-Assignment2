import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


DATA_DIR = "./data"
BATCH_SIZE = 64

CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def get_transform():
    return transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def load_cifar10():
    transform = get_transform()

    train_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.CIFAR10(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform,
    )

    return train_dataset, test_dataset


def prepare_knn_data(dataset):
    images = dataset.data.astype(np.float32) / 255.0
    labels = np.array(dataset.targets)

    mean = np.array(MEAN, dtype=np.float32)
    std = np.array(STD, dtype=np.float32)

    images = (images - mean) / std

    images = images.transpose(0, 3, 1, 2)
    images = images.reshape(len(images), -1)

    return images, labels


def prepare_nn_data(train_dataset, test_dataset,
                    batch_size=BATCH_SIZE):

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, test_loader


if __name__ == "__main__":
    train_dataset, test_dataset = load_cifar10()

    X_train, y_train = prepare_knn_data(train_dataset)
    X_test, y_test = prepare_knn_data(test_dataset)

    print("Training images:", X_train.shape)
    print("Training labels:", y_train.shape)

    print("Testing images:", X_test.shape)
    print("Testing labels:", y_test.shape)

    train_loader, test_loader = prepare_nn_data(
        train_dataset, test_dataset
    )

    images, labels = next(iter(train_loader))

    print("Neural network image batch:", images.shape)
    print("Neural network label batch:", labels.shape)