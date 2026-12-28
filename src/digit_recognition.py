import math

from .model import Model

SQRT_2 = math.sqrt(2)
SQRT_2_PI = math.sqrt(2 * math.pi)

# The gradient has the same shape as the weights: one matrix per layer.
Gradient = list[list[list[float]]]


def sigmoid(x: float) -> float:
    """Squashes any number into the range 0..1. Used by the output layer."""
    if x < -700:  # math.exp would overflow
        return 0.0
    return 1 / (1 + math.exp(-x))


def gelu(x: float) -> float:
    """x times the chance that a standard normal value is below x.

    Close to 0 for negative x and close to x for positive x, with a smooth
    bend in between. Used by the hidden layers.
    """
    return 0.5 * x * (1 + math.erf(x / SQRT_2))


def gelu_slope(x: float) -> float:
    """The derivative of gelu at x."""
    cdf = 0.5 * (1 + math.erf(x / SQRT_2))
    pdf = math.exp(-0.5 * x * x) / SQRT_2_PI
    return cdf + x * pdf


class DigitRecognition:
    """Runs images through the network held in a Model, and learns from them.

    The two hidden layers use GELU; the output layer uses sigmoid so that its
    ten values stay between 0 and 1, like the targets they are compared with.
    """

    def __init__(self, model: Model):
        self.model = model

    def feed_forward(self, pixels: list[float]) -> list[float]:
        """The 10 output activations for one image (784 pixels from 0 to 1)."""
        _, activations = self._forward(pixels)
        return activations[-1]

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

    def empty_gradient(self) -> Gradient:
        """A gradient of all zeros, ready to be added to."""
        return [
            [[0.0] * layer.input_count for _ in range(layer.neuron_count)]
            for layer in self.model.layers
        ]

    def gradient(self, pixels: list[float], label: int) -> Gradient:
        """The slope of the cost with respect to every weight, for one image."""
        totals = self.empty_gradient()
        self.add_gradient(pixels, label, totals)
        return totals

    def add_gradient(self, pixels: list[float], label: int, totals: Gradient) -> float:
        """Backpropagation: adds this image's gradient to `totals`.

        Returns the cost for the image. Adding into an existing gradient lets
        a whole batch of images be summed without building 12,960 new numbers
        for each one.

        Notation: for one neuron, z is its weighted sum of inputs and
        a = activation(z) is its output. `deltas` holds dC/dz for every neuron
        of the layer being worked on. From there the chain rule gives
            dC/dw = dC/dz * dz/dw = delta * (the input that weight multiplies)
        """
        sums, activations = self._forward(pixels)
        outputs = activations[-1]
        layers = self.model.layers

        # Output layer. C = sum (a - y)^2 and a = sigmoid(z), so
        # dC/dz = dC/da * da/dz = 2 (a - y) * a (1 - a).
        deltas = [
            2 * (output - (1.0 if digit == label else 0.0)) * output * (1 - output)
            for digit, output in enumerate(outputs)
        ]

        for number in range(len(layers) - 1, -1, -1):
            layer_totals = totals[number]

            if number == 0:
                # The inputs are the pixels. Most are 0 and contribute nothing,
                # so only the lit ones are visited.
                lit = [(index, value) for index, value in enumerate(pixels) if value]
                for delta, row in zip(deltas, layer_totals):
                    for index, value in lit:
                        row[index] += delta * value
                break

            inputs = activations[number - 1]
            for delta, row in zip(deltas, layer_totals):
                for index, value in enumerate(inputs):
                    row[index] += delta * value

            # Step back one layer. Neuron i of the previous layer feeds every
            # neuron n of this one through weights[n][i], so its dC/da is the
            # sum of those paths; times its own da/dz (GELU) gives its dC/dz.
            weights = layers[number].weights
            previous_sums = sums[number - 1]
            deltas = [
                sum(weights[n][i] * delta for n, delta in enumerate(deltas))
                * gelu_slope(previous_sums[i])
                for i in range(len(inputs))
            ]

        return self.cost(outputs, label)

    def apply_gradient(self, gradient: Gradient, step: float) -> None:
        """Moves every weight a small step against its slope."""
        for layer, layer_gradient in zip(self.model.layers, gradient):
            for row, gradient_row in zip(layer.weights, layer_gradient):
                for index, slope in enumerate(gradient_row):
                    if slope:
                        row[index] -= step * slope

    def _forward(self, pixels: list[float]) -> tuple[list[list[float]], list[list[float]]]:
        """Runs one image through the network, keeping every layer's values.

        Returns (sums, activations), each with one list per layer: the
        weighted sums z and the outputs a = activation(z).
        """
        layers = self.model.layers
        last = len(layers) - 1
        all_sums = []
        all_activations = []

        # First layer: skip the pixels that are 0, which is most of them.
        lit = [(index, value) for index, value in enumerate(pixels) if value]
        sums = [
            sum(neuron_weights[index] * value for index, value in lit)
            for neuron_weights in layers[0].weights
        ]

        for number in range(len(layers)):
            if number > 0:
                inputs = all_activations[-1]
                sums = [
                    sum(weight * value for weight, value in zip(neuron_weights, inputs))
                    for neuron_weights in layers[number].weights
                ]
            activation = sigmoid if number == last else gelu
            all_sums.append(sums)
            all_activations.append([activation(z) for z in sums])

        return all_sums, all_activations
