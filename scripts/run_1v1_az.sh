#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."

if [ -f .env ]; then
  set -a
  . ./.env
  set +a
fi

(cd tetrisenv && uv run python setup.py build_ext --inplace)

mkdir -p logs
ts="$(date +%Y%m%d_%H%M%S)"
log="logs/1v1_az_${ts}.log"
pidfile="logs/1v1_az_${ts}.pid"

setsid uv run train --mode 1v1 \
  --checkpoint-dir checkpoints/1v1_placement_az \
  --num-games 16 --horizon 64 --num-simulations 256 --leaves-per-round 8 \
  --batch-size 512 --max-game-steps 512 --eval-interval 20 \
  --n-step 14 --q-norm --num-epochs 4 --wandb "$@" \
  >"$log" 2>&1 </dev/null &

pid=$!
echo "$pid" >"$pidfile"

echo "Running 1v1 AZ training"
echo "  PID:  $pid   (pidfile: $pidfile)"
echo "  Log:  $log"
