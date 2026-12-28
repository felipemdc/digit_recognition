# digit_recognition
A neural network based on https://www.youtube.com/watch?v=aircAruvnKk&amp;list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi&amp;index=2

## The network

- 784 inputs (28x28 pixels), two hidden layers of 16 neurons, 10 outputs (one per digit).
- No biases. The hidden layers use GELU, the output layer uses sigmoid.
- Trained with backpropagation and mini-batch gradient descent, written in plain Python.

## Usage

Everything runs through four scripts. They need Python 3.10 or newer; on first use they
create a virtual environment in `.venv` and install the project into it.

The model is stored in `data/model.json`, which is not part of the repository. After
cloning, create it by training from scratch:

```bash
./train.sh --reset
```

This takes about two minutes and reaches roughly 95% on the test images.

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
