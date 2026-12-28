"""Loads the MNIST handwritten digits from the files in <project root>/images/.

The files are in the IDX format: a short big-endian header followed by raw
bytes. Images are 28x28 pixels, one byte per pixel (0 = background,
255 = full ink). Labels are one byte each (the digit 0-9).
"""

import gzip
import struct
from pathlib import Path

IMAGES_DIR = Path(__file__).resolve().parent.parent / "images"

IMAGE_MAGIC = 2051
LABEL_MAGIC = 2049


class Dataset:
    """A set of digit images with their labels.

    The pixels are kept as raw bytes (60,000 images as Python float lists
    would take well over a gigabyte); each image is converted when asked for.

        dataset = Dataset.training()
        pixels, label = dataset[0]      # 784 floats in 0..1, and the digit
        for pixels, label in dataset:
            ...
    """

    def __init__(self, pixels: bytes, labels: bytes, rows: int, columns: int):
        self._pixels = pixels
        self._labels = labels
        self.rows = rows
        self.columns = columns
        self.image_size = rows * columns

    @classmethod
    def training(cls, directory: Path | str = IMAGES_DIR / "training") -> "Dataset":
        """The 60,000 images used to train the model."""
        directory = Path(directory)
        return cls.load(
            directory / "train-images-idx3-ubyte.gz",
            directory / "train-labels-idx1-ubyte.gz",
        )

    @classmethod
    def testing(cls, directory: Path | str = IMAGES_DIR / "testing") -> "Dataset":
        """The 10,000 images held back to test the model."""
        directory = Path(directory)
        return cls.load(
            directory / "t10k-images-idx3-ubyte.gz",
            directory / "t10k-labels-idx1-ubyte.gz",
        )

    @classmethod
    def load(cls, images_path: Path | str, labels_path: Path | str) -> "Dataset":
        with gzip.open(images_path, "rb") as f:
            magic, count, rows, columns = struct.unpack(">IIII", f.read(16))
            if magic != IMAGE_MAGIC:
                raise ValueError(f"{images_path}: not an IDX image file")
            pixels = f.read()
        if len(pixels) != count * rows * columns:
            raise ValueError(f"{images_path}: file is truncated")

        with gzip.open(labels_path, "rb") as f:
            magic, label_count = struct.unpack(">II", f.read(8))
            if magic != LABEL_MAGIC:
                raise ValueError(f"{labels_path}: not an IDX label file")
            labels = f.read()
        if len(labels) != label_count or label_count != count:
            raise ValueError(f"{labels_path}: expected {count} labels, found {len(labels)}")

        return cls(pixels, labels, rows, columns)

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, index: int) -> tuple[list[float], int]:
        """Image `index` as (pixels, label), pixels being floats from 0 to 1."""
        return [value / 255 for value in self.raw_pixels(index)], self._labels[index]

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def label(self, index: int) -> int:
        return self._labels[index]

    @property
    def pixel_bytes(self) -> bytes:
        """Every image's pixels (0-255) one after another, in a single block."""
        return self._pixels

    @property
    def label_bytes(self) -> bytes:
        """Every image's label, one byte each."""
        return self._labels

    def raw_pixels(self, index: int) -> bytes:
        """Image `index` as its original bytes (0-255), row by row."""
        if not -len(self) <= index < len(self):
            raise IndexError("image index out of range")
        index %= len(self)
        start = index * self.image_size
        return self._pixels[start : start + self.image_size]

    def to_ascii(self, index: int) -> str:
        """Image `index` drawn with characters, for a quick look in the terminal."""
        shades = " .:-=+*#%@"
        raw = self.raw_pixels(index)
        lines = []
        for row in range(self.rows):
            row_bytes = raw[row * self.columns : (row + 1) * self.columns]
            lines.append("".join(shades[value * len(shades) // 256] * 2 for value in row_bytes))
        return "\n".join(lines)
