"""The network written by hand, behind the same methods as PyTorchDigitModel.

main.py only talks to these methods, so the two versions can be swapped:

    load_data()   read the images and the saved weights
    train()       learn from the training images
    evaluate()    measure on the test images
    test_image()  the pixels and label of one test image
    recognize()   print the outputs for the pixels of one image
    randomize()   replace the saved weights with random ones

Every parameter has a default, so each method can be called with no
arguments, as PyTorchDigitModel's are.
"""

from pathlib import Path

from .dataset import Dataset
from .handwritten.digit_recognition import DigitRecognition
from .handwritten.model import DEFAULT_MODEL_PATH, Model
from .handwritten.training import train


class HandwrittenDigitModel:
    def load_data(self, model_path: Path | str = DEFAULT_MODEL_PATH, reset: bool = False) -> None:
        """Reads the training and test images, and the weights from `model_path`.

        With reset=True the saved weights are ignored and the network starts
        from new random ones.
        """
        self.model_path = Path(model_path)
        self.train_data = Dataset.training()
        self.test_data = Dataset.testing()
        self.network = DigitRecognition(Model.random() if reset else Model.load(self.model_path))

    def train(self, epochs: int = 5, batch_size: int = 10, learning_rate: float = 0.1) -> None:
        """Learns from the 60,000 training images, saving the weights after each epoch."""
        if epochs < 1 or batch_size < 1 or learning_rate <= 0:
            raise ValueError("epochs, batch size and learning rate must be positive")
        train(
            self.network,
            self.train_data,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            save_path=self.model_path,
        )
        print(f"model saved to {self.model_path}")

    def evaluate(self, count: int = 1000) -> None:
        """Prints how many of the first `count` test images are recognised."""
        if count < 1:
            raise ValueError("count must be at least 1")
        count = min(count, len(self.test_data))
        correct = 0
        total_cost = 0.0
        for index in range(count):
            pixels, label = self.test_data[index]
            outputs = self.network.feed_forward(pixels)
            total_cost += self.network.cost(outputs, label)
            if outputs.index(max(outputs)) == label:
                correct += 1
        print(f"test images: {count}")
        print(f"correct:     {correct} ({correct / count:.1%})")
        print(f"average cost: {total_cost / count:.4f}")

    def test_image(self, index: int) -> tuple[list[float], int]:
        """One test image as (pixels, label): 784 floats from 0 to 1, and the digit."""
        if not 0 <= index < len(self.test_data):
            raise ValueError(f"image index must be between 0 and {len(self.test_data) - 1}")
        return self.test_data[index]

    def recognize(self, pixels: list[float], label: int | None = None) -> None:
        """Prints what the network outputs for one image (784 floats from 0 to 1).

        When the right answer is known, pass it as `label` to print the cost too.
        """
        outputs = self.network.feed_forward(pixels)
        for digit, output in enumerate(outputs):
            print(f"  output {digit}: {output:.4f}")
        print(f"prediction: {outputs.index(max(outputs))}")
        if label is not None:
            print(f"cost: {self.network.cost(outputs, label):.4f}")

    def randomize(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        """Replaces the saved weights with new random ones."""
        Model.random().save(model_path)
        print(f"model randomized: {model_path}")
