#!/bin/bash

# Measures how well the saved model recognises the test images.
#
#   ./evaluate.sh              all 10000 test images
#   ./evaluate.sh --count 500  only the first 500
#   ./evaluate.sh --show 3     draw test image 3 and print the outputs for it
set -e  # Exit on error

# Work from the project folder, wherever the script is called from.
cd "$(dirname "$0")"

# Create or update the virtual environment if needed.
./setup_venv.sh --quiet

exec .venv/bin/digit_recognition --count 10000 "$@"
