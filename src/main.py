import argparse
import sys
from pathlib import Path

from .image import load_and_show, to_ascii
from .model_handwritten import HandwrittenDigitModel
from .model_pytorch import PyTorchDigitModel

# Configuration: which version of the network to run.
USE_PYTORCH = True


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="digit_recognition",
        description="Train the model on the training digits and measure it on the test digits.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="path to the model JSON file (default: data/model.json in the project)",
    )
    parser.add_argument(
        "--count",
        type=int,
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
        nargs="?",
        const=True,
        metavar="EPOCHS",
        help="train for this many passes over the 60000 training images (default: 5),"
        " saving the model after each",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        help="how many images to average before each weight update (default: 10)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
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
    arguments = parser.parse_args()

    if arguments.randomize and (arguments.train or arguments.show is not None or arguments.image):
        parser.error("--randomize cannot be combined with --train, --show or --image")
    if arguments.image and (arguments.train or arguments.show is not None):
        parser.error("--image cannot be combined with --train or --show")
    if arguments.reset and not arguments.train:
        parser.error("--reset only makes sense together with --train")
    return arguments


def given(**options) -> dict:
    """Only the options that were set on the command line.

    The others are left out of the call, so the method's own defaults apply.
    """
    return {name: value for name, value in options.items() if value is not None and value is not False}


def main() -> None:
    arguments = parse_arguments()
    model = PyTorchDigitModel() if USE_PYTORCH else HandwrittenDigitModel()

    try:
        if arguments.randomize:
            model.randomize(**given(model_path=arguments.model))
            return

        model.load_data(**given(model_path=arguments.model, reset=arguments.reset))

        if arguments.train is not None:
            # A bare --train (True) leaves the number of epochs to the model.
            epochs = None if arguments.train is True else arguments.train
            model.train(
                **given(
                    epochs=epochs,
                    batch_size=arguments.batch_size,
                    learning_rate=arguments.learning_rate,
                )
            )

        if arguments.image is not None:
            pixels = load_and_show(arguments.image)
            model.recognize(pixels)
        elif arguments.show is not None:
            pixels, label = model.test_image(arguments.show)
            print(to_ascii(pixels))
            print(f"label: {label}")
            model.recognize(pixels, label)
        else:
            model.evaluate(**given(count=arguments.count))
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
