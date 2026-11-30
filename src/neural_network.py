import torch
import torch.nn as nn


class CNNClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x
    
if __name__ == "__main__":

    model = CNNClassifier()

    X = torch.randn(64, 3, 32, 32)

    output = model(X)

    print(model)
    print("Input shape:", X.shape)
    print("Output shape:", output.shape)

    total_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", total_params)

    assert output.shape == (64, 10)

    print("Model test passed!")