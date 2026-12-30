import json
import random
from dataclasses import dataclass
from pathlib import Path

# 28x28 input pixels, two hidden layers of 16, 10 outputs (digits 0-9).
INPUT_SIZE = 28 * 28
LAYER_SIZES = [16, 16, 10]

# <project root>/data/model.json, found relative to this file (src/handwritten/model.py).
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "model.json"


@dataclass
class Layer:
    """One layer of neurons and the weights coming into it.

    weights[n][i] is the weight from input i to neuron n, so the matrix has
    neuron_count rows and input_count columns. No bias for now.
    """

    neuron_count: int
    input_count: int
    weights: list[list[float]]

    @classmethod
    def random(cls, neuron_count: int, input_count: int) -> "Layer":
        # Scale by the number of inputs so the sums don't blow up.
        limit = 1 / input_count**0.5
        weights = [
            [random.uniform(-limit, limit) for _ in range(input_count)]
            for _ in range(neuron_count)
        ]
        return cls(neuron_count, input_count, weights)

    @classmethod
    def from_dict(cls, data: dict, neuron_count: int, input_count: int) -> "Layer":
        weights = data.get("weights")
        if weights is None:
            raise ValueError("layer has no weights")
        if len(weights) != neuron_count or any(len(row) != input_count for row in weights):
            raise ValueError(
                f"expected weights of shape {neuron_count}x{input_count}"
            )
        return cls(neuron_count, input_count, weights)

    def to_dict(self) -> dict:
        return {"neuron_count": self.neuron_count, "weights": self.weights}


@dataclass
class Model:
    """The three weighted layers: layer1 (16), layer2 (16), output (10)."""

    layers: list[Layer]

    @classmethod
    def random(cls) -> "Model":
        """A new model with random weights."""
        layers = []
        input_count = INPUT_SIZE
        for neuron_count in LAYER_SIZES:
            layers.append(Layer.random(neuron_count, input_count))
            input_count = neuron_count
        return cls(layers)

    @classmethod
    def load(cls, path: Path | str = DEFAULT_MODEL_PATH) -> "Model":
        """Read the model from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        layer_dicts = data.get("layers", [])
        if len(layer_dicts) != len(LAYER_SIZES):
            raise ValueError(f"{path}: expected {len(LAYER_SIZES)} layers, found {len(layer_dicts)}")

        layers = []
        input_count = INPUT_SIZE
        for number, (layer_dict, neuron_count) in enumerate(zip(layer_dicts, LAYER_SIZES), start=1):
            try:
                layers.append(Layer.from_dict(layer_dict, neuron_count, input_count))
            except ValueError as error:
                raise ValueError(f"{path}: layer {number}: {error}") from None
            input_count = neuron_count
        return cls(layers)

    def save(self, path: Path | str = DEFAULT_MODEL_PATH) -> None:
        """Write the model to a JSON file, replacing what is there."""
        path = Path(path)
        # Write to a temporary file first so a crash can't leave half a model.
        temporary = path.with_suffix(path.suffix + ".tmp")
        with open(temporary, "w", encoding="utf-8") as f:
            f.write(self._to_pretty_json())
        temporary.replace(path)

    def _to_pretty_json(self) -> str:
        """Indented JSON with one neuron's weights per line.

        json.dump(indent=4) would put every single weight on its own line
        (about 13,000 lines), so the layout is built by hand instead.
        """
        layer_blocks = []
        for layer in self.layers:
            rows = ",\n".join(f"                {json.dumps(row)}" for row in layer.weights)
            layer_blocks.append(
                "        {\n"
                f'            "neuron_count": {layer.neuron_count},\n'
                '            "weights": [\n'
                f"{rows}\n"
                "            ]\n"
                "        }"
            )
        return '{\n    "layers": [\n' + ",\n".join(layer_blocks) + "\n    ]\n}\n"
