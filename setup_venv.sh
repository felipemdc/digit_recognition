#!/bin/bash

# Creates the virtual environment in .venv and installs the project into it.
# Safe to run any time: it only does work when something is missing or
# pyproject.toml has changed since the last install.
#
#   ./setup_venv.sh            set up, and say what was done
#   ./setup_venv.sh --quiet    print nothing when already up to date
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
elif [ "$1" != "--quiet" ]; then
    echo "Virtual environment is up to date."
fi
