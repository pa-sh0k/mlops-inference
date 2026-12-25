#!/usr/bin/env bash
# Run one load-test scenario against a fresh container of the published image.
#
#   loadtest/run.sh RESULT WORKERS SCRIPT [NAME=VALUE ...]
#   loadtest/run.sh ramp-w4 4 ramp.js
#   loadtest/run.sh steady-w4 4 rate.js RATE=3000 DURATION=180
#
# k6 and the server share a private Docker network. Writes the k6 summary to
# results/RESULT.json and `docker stats` samples of the server to results/RESULT.stats.csv.
set -euo pipefail

result="$1" workers="$2" script="$3"
shift 3
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="${IMAGE:-ghcr.io/pa-sh0k/mlops-inference:1.0.0}"
K6_IMAGE="${K6_IMAGE:-grafana/k6:2.4.0}"
network="loadtest-$$" server="loadtest-server-$$" k6="loadtest-k6-$$"
stats="$ROOT/loadtest/results/$result.stats.csv"

cleanup() {
    if [[ -n "${sampler:-}" ]]; then
        kill "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
    fi
    docker rm -f "$server" "$k6" >/dev/null 2>&1 || true
    docker network rm "$network" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker network create "$network" >/dev/null
docker run -d --name "$server" --network "$network" --network-alias inference \
    --cpus 4 --memory 1g -e WORKERS="$workers" "$IMAGE" >/dev/null
until docker exec "$server" python -c \
    "import urllib.request as r; r.urlopen('http://127.0.0.1:8080/v2/health/ready', timeout=2)" \
    2>/dev/null; do sleep 0.5; done
sleep 2 # let every worker finish loading

echo "seconds,cpu_percent,memory" >"$stats"
start=$SECONDS
while sample="$(docker stats --no-stream --format '{{.CPUPerc}},{{.MemUsage}}' "$server" 2>/dev/null)"; do
    echo "$((SECONDS - start)),${sample%% /*}" >>"$stats"
done &
sampler=$!

env_args=(-e RESULT="$result")
for pair in "$@"; do env_args+=(-e "$pair"); done
docker run --rm --name "$k6" --network "$network" --memory 768m -v "$ROOT:/repo" \
    "${env_args[@]}" "$K6_IMAGE" run --quiet --no-usage-report "/repo/loadtest/$script"
