import argparse
import sys
from pathlib import Path

from .dataset import Dataset
from .digit_recognition import DigitRecognition
from .model import DEFAULT_MODEL_PATH, Model
from .training import train

# Configuration
USE_PYTORCH = True

def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="digit_recognition",
        description="Train the model on the training digits and measure it on the test digits.",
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
    parser.add_argument(
        "--train",
        type=int,
        metavar="EPOCHS",
        help="train for this many passes over the 60000 training images, saving the model after each",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="how many images to average before each weight update (default: 10)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.1,
        help="how far the weights move on each update (default: 0.1)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="with --train: start from new random weights instead of the saved model",
    )
    parser.add_argument(
        "--image",
        type=Path,
        metavar="FILE",
        help="recognise the digit in one image file (PNG or similar) and print the outputs",
    )
    parser.add_argument(
        "--randomize",
        action="store_true",
        help="replace the saved model with new random weights, then stop",
    )
    return parser.parse_args()


def print_outputs(outputs: list[float]) -> None:
    for digit, output in enumerate(outputs):
        print(f"  output {digit}: {output:.4f}")
    print(f"prediction: {outputs.index(max(outputs))}")


def show_image(network: DigitRecognition, testing: Dataset, index: int) -> None:
    pixels, label = testing[index]
    outputs = network.feed_forward(pixels)
    print(testing.to_ascii(index))
    print(f"label: {label}")
    print_outputs(outputs)
    print(f"cost: {network.cost(outputs, label):.4f}")


def recognise_file(network: DigitRecognition, path: Path) -> None:
    # Imported here so the other commands work without the image library.
    from .image import load_image, to_ascii

    pixels = load_image(path)
    print(to_ascii(pixels))
    print(f"file: {path}")
    print_outputs(network.feed_forward(pixels))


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

    if arguments.randomize:
        if arguments.train is not None or arguments.show is not None or arguments.image is not None:
            print("error: --randomize cannot be combined with --train, --show or --image", file=sys.stderr)
            sys.exit(1)
        try:
            Model.random().save(arguments.model)
        except OSError as error:
            print(f"error: {error}", file=sys.stderr)
            sys.exit(1)
        print(f"model randomized: {arguments.model}")
        return

    if arguments.image is not None:
        if arguments.train is not None or arguments.show is not None:
            print("error: --image cannot be combined with --train or --show", file=sys.stderr)
            sys.exit(1)
        try:
            recognise_file(DigitRecognition(Model.load(arguments.model)), arguments.image)
        except (OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            sys.exit(1)
        return

    if arguments.reset and arguments.train is None:
        print("error: --reset only makes sense together with --train", file=sys.stderr)
        sys.exit(1)
    if arguments.train is not None and (
        arguments.train < 1 or arguments.batch_size < 1 or arguments.learning_rate <= 0
    ):
        print("error: --train, --batch-size and --learning-rate must be positive", file=sys.stderr)
        sys.exit(1)

    try:
        model = Model.random() if arguments.reset else Model.load(arguments.model)
        testing = Dataset.testing()
        training = Dataset.training() if arguments.train is not None else None
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)

    network = DigitRecognition(model)

    if training is not None:
        train(
            network,
            training,
            epochs=arguments.train,
            batch_size=arguments.batch_size,
            learning_rate=arguments.learning_rate,
            save_path=arguments.model,
        )
        print(f"model saved to {arguments.model}")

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
