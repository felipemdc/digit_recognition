"""Turns a PNG file into the 784 pixel values the network expects.

The network was trained on MNIST images, which all look the same way: a
light digit on a black background, scaled to fit a 20x20 box and placed in a
28x28 image so that its centre of mass is in the middle. A picture drawn by
hand is prepared the same way here, otherwise the network does poorly on it.
"""

from pathlib import Path

from PIL import Image, ImageOps

SIZE = 28          # width and height the network expects
DIGIT_BOX = 20     # the digit itself is scaled to fit this box
INK_THRESHOLD = 50  # pixel values (0-255) below this count as background


def load_image(path: Path | str) -> list[float]:
    """Reads an image file and returns 784 floats from 0 (background) to 1 (ink)."""
    with Image.open(path) as opened:
        image = _to_grayscale(opened)

    # MNIST is light ink on a dark background. A dark digit on a light
    # background, as most drawings are, is inverted.
    if _border_brightness(image) > 127:
        image = ImageOps.invert(image)

    # An image that already is 28x28 is taken to be in MNIST form.
    if image.size != (SIZE, SIZE):
        image = _normalize(image)

    return [value / 255 for value in image.getdata()]


def load_and_show(path: Path | str) -> list[float]:
    """Reads an image file, draws it in the terminal and returns its pixels."""
    pixels = load_image(path)
    print(to_ascii(pixels))
    print(f"file: {path}")
    return pixels


def to_ascii(pixels: list[float]) -> str:
    """784 pixels drawn with characters, for a quick look in the terminal."""
    shades = " .:-=+*#%@"
    lines = []
    for row in range(SIZE):
        row_pixels = pixels[row * SIZE : (row + 1) * SIZE]
        lines.append("".join(shades[min(int(value * len(shades)), len(shades) - 1)] * 2 for value in row_pixels))
    return "\n".join(lines)


def _to_grayscale(image: Image.Image) -> Image.Image:
    """Grayscale copy of the image, with transparent areas shown as white."""
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, rgba).convert("L")


def _border_brightness(image: Image.Image) -> float:
    """Average value of the pixels along the four edges."""
    width, height = image.size
    pixels = image.load()
    edge = [pixels[x, y] for x in range(width) for y in (0, height - 1)]
    edge += [pixels[x, y] for y in range(height) for x in (0, width - 1)]
    return sum(edge) / len(edge)


def _normalize(image: Image.Image) -> Image.Image:
    """Crops to the digit, scales it to 20x20 and centres it in a 28x28 image."""
    # Cut away the empty space around the ink.
    ink = image.point(lambda value: 255 if value >= INK_THRESHOLD else 0)
    box = ink.getbbox()
    if box is None:
        raise ValueError("the image is blank")
    digit = image.crop(box)

    # Scale so that the longer side is 20 pixels, keeping the proportions.
    scale = DIGIT_BOX / max(digit.size)
    new_size = (max(1, round(digit.width * scale)), max(1, round(digit.height * scale)))
    digit = digit.resize(new_size, Image.LANCZOS)

    # Place it so that the centre of mass of the ink is the centre of the image.
    values = list(digit.getdata())
    total = sum(values)
    if total == 0:
        raise ValueError("the image is blank")
    centre_x = sum(value * (index % digit.width) for index, value in enumerate(values)) / total
    centre_y = sum(value * (index // digit.width) for index, value in enumerate(values)) / total
    left = round(SIZE / 2 - centre_x - 0.5)
    top = round(SIZE / 2 - centre_y - 0.5)
    left = min(max(left, 0), SIZE - digit.width)
    top = min(max(top, 0), SIZE - digit.height)

    result = Image.new("L", (SIZE, SIZE), 0)
    result.paste(digit, (left, top))
    return result
