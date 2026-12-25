#!/usr/bin/env bash
# Start a dependent job only after the earlier process exits and publishes its summary.
set -eu
pid=$1
result=$2
shift 2
while kill -0 "$pid" 2>/dev/null; do sleep 3; done
test -s "$result"
exec bash launch.sh "$@"
