#!/bin/bash

# Recognises the digit in one image file with the saved model.
#
#   ./recognize.sh                    the sample image, images/samples/seven.png
#   ./recognize.sh my_digit.png       your own image, any size
#
# Draw one digit, dark on light or light on dark, with some empty space
# around it. It is cropped, scaled and centred the way the training images are.
set -e  # Exit on error

# Remember where we were called from, so a relative file path still works.
called_from="$PWD"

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

image="${1:-images/samples/seven.png}"
if [ $# -gt 0 ]; then
    shift
    # A relative path is relative to where the script was called from.
    [[ "$image" != /* ]] && image="$called_from/$image"
fi

exec .venv/bin/digit_recognition --image "$image" "$@"
