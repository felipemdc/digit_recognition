from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from .dataset import Dataset

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_DIR / "data" / "model_pytorch.pt"


def to_tensors(dataset: Dataset) -> TensorDataset:
    """The images and labels of one of our datasets, as PyTorch tensors.

    The images become one tensor of shape (count, 1, 28, 28) with the pixels
    scaled to 0..1, like x / 255.0; the labels one tensor of whole numbers.
    """
    # bytearray() makes a writable copy, which torch.frombuffer asks for.
    pixels = torch.frombuffer(bytearray(dataset.pixel_bytes), dtype=torch.uint8)
    labels = torch.frombuffer(bytearray(dataset.label_bytes), dtype=torch.uint8)
    images = pixels.reshape(len(dataset), 1, dataset.rows, dataset.columns) / 255
    return TensorDataset(images, labels.long())


class PyTorchDigitModel:
    def load_data(self, model_path: Path | str = DEFAULT_MODEL_PATH, reset: bool = False) -> None:
        """Reads the training and test images, and the weights from `model_path`.

        With reset=True the saved weights are ignored and the network starts
        from new random ones.
        """
        self.model_path = Path(model_path)

        # Data: the same files in images/ that the handwritten version reads.
        self.train_data = to_tensors(Dataset.training())
        self.test_data = to_tensors(Dataset.testing())

        self.model = self._new_network()
        if not reset:
            self.model.load_state_dict(torch.load(self.model_path))
        self.loss_function = nn.MSELoss(reduction="sum")

    def train(self, epochs: int = 5, batch_size: int = 10, learning_rate: float = 0.1) -> None:
        """Learns from the 60,000 training images, saving the weights after each epoch."""
        if epochs < 1 or batch_size < 1 or learning_rate <= 0:
            raise ValueError("epochs, batch size and learning rate must be positive")
        train_loader = DataLoader(self.train_data, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.SGD(self.model.parameters(), lr=learning_rate)

        # Training: this loop is what model.fit() does for you in Keras
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            for images, labels in train_loader:
                targets = nn.functional.one_hot(labels, num_classes=10).float()
                loss = self.loss_function(self.model(images), targets) / len(images)

                optimizer.zero_grad()   # clear the slopes from the previous batch
                loss.backward()         # backpropagation: compute every slope
                optimizer.step()        # move the weights against their slopes
                total_loss += loss.item()

            torch.save(self.model.state_dict(), self.model_path)
            print(f"epoch {epoch} of {epochs}: average loss {total_loss / len(train_loader):.4f}", flush=True)
        print(f"model saved to {self.model_path}")

    def evaluate(self, count: int = 1000) -> None:
        """Prints how many of the first `count` test images are recognised."""
        if count < 1:
            raise ValueError("count must be at least 1")
        count = min(count, len(self.test_data))
        test_loader = DataLoader(Subset(self.test_data, range(count)), batch_size=1000)
        correct = 0
        total_cost = 0.0
        with torch.no_grad():
            for images, labels in test_loader:
                outputs = self.model(images)
                targets = nn.functional.one_hot(labels, num_classes=10).float()
                correct += (outputs.argmax(dim=1) == labels).sum().item()
                # Sum of squared differences per image, as in the handwritten version.
                total_cost += ((outputs - targets) ** 2).sum().item()
        print(f"test images: {count}")
        print(f"correct:     {correct} ({correct / count:.1%})")
        print(f"average cost: {total_cost / count:.4f}")

    def test_image(self, index: int) -> tuple[list[float], int]:
        """One test image as (pixels, label): 784 floats from 0 to 1, and the digit."""
        if not 0 <= index < len(self.test_data):
            raise ValueError(f"image index must be between 0 and {len(self.test_data) - 1}")
        image, label = self.test_data[index]
        return image.flatten().tolist(), int(label)

    def recognize(self, pixels: list[float], label: int | None = None) -> None:
        """Prints what the network outputs for one image (784 floats from 0 to 1).

        When the right answer is known, pass it as `label` to print the cost too.
        """
        with torch.no_grad():
            outputs = self.model(torch.tensor(pixels).reshape(1, 1, 28, 28))[0]
        for digit, output in enumerate(outputs.tolist()):
            print(f"  output {digit}: {output:.4f}")
        print(f"prediction: {int(outputs.argmax())}")
        if label is not None:
            # Sum of squared differences, as in evaluate().
            target = nn.functional.one_hot(torch.tensor(label), num_classes=10).float()
            print(f"cost: {((outputs - target) ** 2).sum().item():.4f}")

    def randomize(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        """Replaces the saved weights with new random ones."""
        torch.save(self._new_network().state_dict(), model_path)
        print(f"model randomized: {model_path}")

    @staticmethod
    def _new_network() -> nn.Sequential:
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 16, bias=False), nn.GELU(),
            nn.Linear(16, 16, bias=False), nn.GELU(),
            nn.Linear(16, 10, bias=False), nn.Sigmoid(),
        )
