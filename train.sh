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

if [ ! -d ".venv" ]; then
    echo "Creating virtual environment in .venv ..."
    python3 -m venv .venv
fi

# Install (in editable mode) on first use, and again when pyproject.toml changes.
if [ ! -x ".venv/bin/digit_recognition" ] || [ "pyproject.toml" -nt ".venv/bin/digit_recognition" ]; then
    echo "Installing the project ..."
    .venv/bin/pip install --quiet --disable-pip-version-check -e .
    touch .venv/bin/digit_recognition
fi

# The first argument is the number of epochs, unless it is an option.
epochs=5
if [ $# -gt 0 ] && [[ "$1" != -* ]]; then
    epochs="$1"
    shift
fi

exec .venv/bin/digit_recognition --train "$epochs" --count 10000 "$@"
