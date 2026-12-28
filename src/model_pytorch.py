import torch

from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

class PyTorchDigitModel:
    def load_data(self, model_path: Path | str, reset: bool = False) -> None:
        # Data: ToTensor() scales the pixels to 0..1, like x / 255.0
        to_tensor = transforms.ToTensor()
        self.train_data = datasets.MNIST("mnist_data", train=True, download=True, transform=to_tensor)
        self.test_data = datasets.MNIST("mnist_data", train=False, download=True, transform=to_tensor)
        self.train_loader = DataLoader(self.train_data, batch_size=32, shuffle=True)
        self.test_loader = DataLoader(self.test_data, batch_size=1000)

        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 16, bias=False), nn.Sigmoid(),
            nn.Linear(16, 16, bias=False), nn.Sigmoid(),
            nn.Linear(16, 10, bias=False), nn.Sigmoid(),
        )
        self.loss_function = nn.MSELoss()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)

    def train(self, epochs: int = 5, batch_size: int = 10, learning_rate: float = 0.1) -> None:
        # Training: this loop is what model.fit() does for you in Keras
        for epoch in range(epochs):
            for images, labels in self.train_loader:
                targets = nn.functional.one_hot(labels, num_classes=10).float()
                loss = self.loss_function(self.model(images), targets)

                self.optimizer.zero_grad()   # clear the slopes from the previous batch
                loss.backward()              # backpropagation: compute every slope
                self.optimizer.step()        # move the weights against their slopes

    def evaluate(self, count: int = 1000) -> None:
            # Evaluation on the test set
            correct = 0
            with torch.no_grad():
                for images, labels in self.test_loader:
                    correct += (self.model(images).argmax(dim=1) == labels).sum().item()
            print(f"epoch {self.epoch + 1}: {correct / len(self.test_data):.1%}")
