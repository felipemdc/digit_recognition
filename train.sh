#!/bin/bash

# Trains the model and saves it to data/model.json.
#
#   ./train.sh                 5 passes over the training images
#   ./train.sh 10              10 passes
#   ./train.sh 3 --reset       start again from random weights
#   ./train.sh 3 --learning-rate 0.3 --batch-size 20
set -e  # Exit on error

# Work from the project folder, wherever the script is called from.
cd "$(dirname "$0")"

# Create or update the virtual environment if needed.
./setup_venv.sh --quiet

# The first argument is the number of epochs, unless it is an option.
epochs=5
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then
    epochs="$1"
    shift
fi

exec .venv/bin/digit_recognition --train "$epochs" --count 10000 "$@"
