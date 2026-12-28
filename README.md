# digit_recognition
A neural network based on https://www.youtube.com/watch?v=aircAruvnKk&amp;list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi&amp;index=2

## The network

- 784 inputs (28x28 pixels), two hidden layers of 16 neurons, 10 outputs (one per digit).
- No biases. The hidden layers use GELU, the output layer uses sigmoid.
- Trained with backpropagation and mini-batch gradient descent.

## Two versions

The same network exists twice, behind the same methods (`load_data`, `train`, `evaluate`,
`show`, `recognize`, `randomize`), so that one can be checked against the other:

| | Handwritten | PyTorch |
|---|---|---|
| Class | `HandwrittenDigitModel` in `src/model_handwritten.py` | `PyTorchDigitModel` in `src/model_pytorch.py` |
| How | plain Python lists, backpropagation written out | `torch.nn` layers, autograd and SGD |
| Saved weights | `data/model.json` (readable text) | `data/model_pytorch.pt` (PyTorch's binary format) |
| One training epoch | about 25 seconds | a few seconds |

Choose the version with one constant at the top of `src/main.py`:

```python
USE_PYTORCH = True   # False runs the handwritten version
```

Both read the same images from `images/`, take the same options and reach about the same
accuracy. Each keeps its own weights file, and neither file is part of the repository.

## Usage

Everything runs through the scripts below. They need Python 3.10 or newer.

After cloning, create the weights of the selected version by training from scratch:

```bash
./train.sh --reset
```

This takes about two minutes for the handwritten version and under half a minute for the
PyTorch one, and reaches roughly 94% on the test images.

### setup_venv.sh

Creates a virtual environment in `.venv` and installs the project into it, including
PyTorch (several hundred megabytes). The other scripts call it themselves, so running it
by hand is only needed before using the project some other way, such as debugging in
VS Code.

```bash
./setup_venv.sh
```

It is safe to run at any time: it only does work when `.venv` is missing or
`pyproject.toml` has changed.

### train.sh

Trains the model on the 60,000 training images, saves it, and then measures it on the
test images. Training continues from the saved model unless `--reset` is given.

```bash
./train.sh                     # 5 passes (epochs) over the training images
./train.sh 10                  # 10 passes
./train.sh 3 --reset           # start again from random weights
./train.sh 3 --learning-rate 0.3 --batch-size 20
```

### evaluate.sh

Measures how many of the test images the saved model gets right.

```bash
./evaluate.sh                  # all 10,000 test images
./evaluate.sh --count 500      # only the first 500
./evaluate.sh --show 3         # draw test image 3 and print the ten outputs for it
```

### recognize.sh

Recognises the digit in one image file.

```bash
./recognize.sh                       # the sample, images/samples/seven.png
./recognize.sh path/to/my_digit.png  # your own image
```

`images/samples/` also holds four larger drawn digits to try: `zero.png`, `one.png`,
`four.png` and `seven_transparent.png` (`seven.png` is a 28x28 image from the test set).

The image can be any size, dark on light or light on dark. Draw one digit with thick
strokes and some empty space around it; it is cropped, scaled and centred the same way
as the training images before the network sees it.

### randomize.sh

Replaces the saved model with new random weights, to get an untrained network (about
10% correct, which is guessing).

```bash
./randomize.sh
```

## Data

The files in `images/` are unmodified copies of the MNIST database of handwritten digits
by Yann LeCun, Corinna Cortes and Christopher J.C. Burges: 60,000 training images and
10,000 test images, 28x28 pixels each.

Yann LeCun and Corinna Cortes hold the copyright of the MNIST dataset, which is derived
from the original NIST datasets. It is made available under the terms of the
[Creative Commons Attribution-Share Alike 3.0 license](https://creativecommons.org/licenses/by-sa/3.0/).
