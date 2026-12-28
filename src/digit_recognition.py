import math

from .model import Model


def sigmoid(x: float) -> float:
    """Squashes any number into the range 0..1."""
    if x < -700:  # math.exp would overflow
        return 0.0
    return 1 / (1 + math.exp(-x))


class DigitRecognition:
    """Runs images through the network held in a Model."""

    def __init__(self, model: Model):
        self.model = model

    def feed_forward(self, pixels: list[float]) -> list[float]:
        """The 10 output activations for one image (784 pixels from 0 to 1).

        Each neuron's activation is sigmoid(sum of weight * input); the
        activations of one layer are the inputs of the next.
        """
        activations = pixels
        for layer in self.model.layers:
            activations = [
                sigmoid(sum(weight * value for weight, value in zip(neuron_weights, activations)))
                for neuron_weights in layer.weights
            ]
        return activations

    def predict(self, pixels: list[float]) -> int:
        """The digit the network thinks the image shows: the strongest output."""
        outputs = self.feed_forward(pixels)
        return outputs.index(max(outputs))

    @staticmethod
    def cost(outputs: list[float], label: int) -> float:
        """How wrong the outputs are for one image.

        The expected output is 1 for the neuron of the right digit and 0 for
        the other nine; the cost is the sum of the squared differences.
        """
        return sum(
            (output - (1.0 if digit == label else 0.0)) ** 2
            for digit, output in enumerate(outputs)
        )
