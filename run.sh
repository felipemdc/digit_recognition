#!/bin/bash

# Run the digit recognition script using pyproject.toml entry points
set -e  # Exit on error

# Install in development mode to use project.scripts entry point
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi

export PATH="$PYTHONPATH:$PYTHONPATH/.venv/bin:$PYTHONPATH/bin"

pip install --quiet -e "." 2>/dev/null || true

echo "Running digit recognition..."
digitrecognition "$@"
