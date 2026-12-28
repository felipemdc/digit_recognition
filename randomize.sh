#!/bin/bash

# Replaces data/model.json with new random weights (an untrained model).
#
#   ./randomize.sh
#   ./randomize.sh --model other.json
set -e  # Exit on error

# Work from the project folder, wherever the script is called from.
cd "$(dirname "$0")"

# Create or update the virtual environment if needed.
./setup_venv.sh --quiet

exec .venv/bin/digit_recognition --randomize "$@"
