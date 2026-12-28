#!/bin/bash

# Measures how well the saved model recognises the test images.
#
#   ./evaluate.sh              all 10000 test images
#   ./evaluate.sh --count 500  only the first 500
#   ./evaluate.sh --show 3     draw test image 3 and print the outputs for it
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

exec .venv/bin/digit_recognition --count 10000 "$@"
