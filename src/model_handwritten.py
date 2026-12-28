"""The network written by hand, behind the same methods as PyTorchDigitModel.

main.py only talks to these methods, so the two versions can be swapped:

    load_data()   read the images and the saved weights
    train()       learn from the training images
    evaluate()    measure on the test images

Every parameter has a default, so each method can be called with no
arguments, as PyTorchDigitModel's are.
"""

from pathlib import Path

from .dataset import Dataset
from .digit_recognition import DigitRecognition
from .model import DEFAULT_MODEL_PATH, Model
from .training import train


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

    # The methods below have no counterpart in PyTorchDigitModel yet.

    def show(self, index: int) -> None:
        """Draws one test image and prints what the network outputs for it."""
        if not 0 <= index < len(self.test_data):
            raise ValueError(f"image index must be between 0 and {len(self.test_data) - 1}")
        pixels, label = self.test_data[index]
        outputs = self.network.feed_forward(pixels)
        print(self.test_data.to_ascii(index))
        print(f"label: {label}")
        self._print_outputs(outputs)
        print(f"cost: {self.network.cost(outputs, label):.4f}")

    def recognize(self, image_path: Path | str) -> None:
        """Recognises the digit in one image file (PNG or similar)."""
        # Imported here so the other methods work without the image library.
        from .image import load_image, to_ascii

        pixels = load_image(image_path)
        print(to_ascii(pixels))
        print(f"file: {image_path}")
        self._print_outputs(self.network.feed_forward(pixels))

    def randomize(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        """Replaces the saved weights with new random ones."""
        Model.random().save(model_path)
        print(f"model randomized: {model_path}")

    @staticmethod
    def _print_outputs(outputs: list[float]) -> None:
        for digit, output in enumerate(outputs):
            print(f"  output {digit}: {output:.4f}")
        print(f"prediction: {outputs.index(max(outputs))}")
