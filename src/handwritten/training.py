import random
import time
from pathlib import Path

from ..dataset import Dataset
from .digit_recognition import DigitRecognition


def train(
    network: DigitRecognition,
    training: Dataset,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    save_path: Path | None = None,
) -> None:
    """Teaches the network with mini-batch gradient descent.

    One epoch is one pass over all the training images, in random order.
    They are taken a batch at a time: the gradients of the batch are averaged
    and every weight moves `learning_rate` times that average, downhill.

    The model is saved after every epoch, so stopping early loses little.
    """
    order = list(range(len(training)))
    report_every = max(batch_size, 10_000 // batch_size * batch_size)

    for epoch in range(1, epochs + 1):
        started = time.time()
        random.shuffle(order)
        total_cost = 0.0

        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]

            totals = network.empty_gradient()
            for index in batch:
                pixels, label = training[index]
                total_cost += network.add_gradient(pixels, label, totals)
            network.apply_gradient(totals, learning_rate / len(batch))

            done = start + len(batch)
            if done % report_every == 0 and done < len(order):
                print(f"  epoch {epoch}: {done} of {len(order)} images", flush=True)

        if save_path is not None:
            network.model.save(save_path)

        seconds = time.time() - started
        print(
            f"epoch {epoch} of {epochs}: average cost {total_cost / len(order):.4f}"
            f" ({seconds:.0f} s)",
            flush=True,
        )
