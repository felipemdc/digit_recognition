#!/bin/bash

# Replaces data/model.json with new random weights (an untrained model).
#
#   ./randomize.sh
#   ./randomize.sh --model other.json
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

exec .venv/bin/digit_recognition --randomize "$@"
