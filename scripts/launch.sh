#!/bin/bash
# Usage: scripts/launch.sh NAME CMD...   (run from repo root)
# Starts CMD detached, logs to runs/NAME/log, writes the real pid to runs/NAME/pid.
name=$1; shift
mkdir -p runs/$name
setsid bash -c 'echo $$ > runs/'"$name"'/pid; source .venv/bin/activate; export PYTHONPATH=src; exec "$@"' _ "$@" > runs/$name/log 2>&1 < /dev/null &
sleep 1; echo "started $name pid $(cat runs/$name/pid)"
