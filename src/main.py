import argparse
import sys
from pathlib import Path

from .dataset import Dataset
from .digit_recognition import DigitRecognition
from .model import DEFAULT_MODEL_PATH, Model


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="digitrecognition",
        description="Measure how well the model recognises the test digits.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="path to the model JSON file (default: data/model.json in the project)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=1000,
        help="how many test images to evaluate (default: 1000, the full set is 10000)",
    )
    parser.add_argument(
        "--show",
        type=int,
        metavar="INDEX",
        help="draw one test image and print what the network outputs for it",
    )
    return parser.parse_args()


def show_image(network: DigitRecognition, testing: Dataset, index: int) -> None:
    pixels, label = testing[index]
    outputs = network.feed_forward(pixels)
    print(testing.to_ascii(index))
    print(f"label: {label}")
    for digit, output in enumerate(outputs):
        print(f"  output {digit}: {output:.4f}")
    print(f"prediction: {outputs.index(max(outputs))}")
    print(f"cost: {network.cost(outputs, label):.4f}")


def evaluate(network: DigitRecognition, testing: Dataset, count: int) -> None:
    count = min(count, len(testing))
    correct = 0
    total_cost = 0.0
    for index in range(count):
        pixels, label = testing[index]
        outputs = network.feed_forward(pixels)
        total_cost += network.cost(outputs, label)
        if outputs.index(max(outputs)) == label:
            correct += 1
    print(f"test images: {count}")
    print(f"correct:     {correct} ({correct / count:.1%})")
    print(f"average cost: {total_cost / count:.4f}")


def main() -> None:
    arguments = parse_arguments()

    try:
        model = Model.load(arguments.model)
        testing = Dataset.testing()
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)

    network = DigitRecognition(model)

    if arguments.show is not None:
        if not 0 <= arguments.show < len(testing):
            print(f"error: --show must be between 0 and {len(testing) - 1}", file=sys.stderr)
            sys.exit(1)
        show_image(network, testing, arguments.show)
    else:
        if arguments.count < 1:
            print("error: --count must be at least 1", file=sys.stderr)
            sys.exit(1)
        evaluate(network, testing, arguments.count)


if __name__ == "__main__":
    main()
