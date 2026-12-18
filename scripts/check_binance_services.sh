#!/usr/bin/env bash
# Run from anywhere: scripts/check_binance_services.sh
# Optional: MAX_DATA_AGE_SECONDS=1800 scripts/check_binance_services.sh
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

if ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: docker is not installed or not on PATH" >&2
  exit 2
fi
if ! docker compose version >/dev/null 2>&1; then
  echo "ERROR: Docker Compose plugin is not available" >&2
  exit 2
fi

MAX_DATA_AGE_SECONDS="${MAX_DATA_AGE_SECONDS:-900}"
services=(
  spot-depth
  spot-trades
  spot-klines-1m
  usdm-depth
  usdm-aggtrades
  usdm-klines-1m
  usdm-funding-mark
  usdm-finalized-funding
)

failures=0

echo "Checking ${#services[@]} Binance collector services in $PROJECT_DIR"
echo "Data freshness threshold: ${MAX_DATA_AGE_SECONDS}s (finalized funding age is informational)"

for service in "${services[@]}"; do
  echo
  echo "[$service]"

  container_id="$(docker compose ps --all --quiet "$service" | head -n 1)"
  if [[ -z "$container_id" ]]; then
    echo "  FAIL: container not found"
    ((failures += 1))
    continue
  fi

  state="$(docker inspect --format '{{.State.Status}}' "$container_id" 2>/dev/null || true)"
  restarts="$(docker inspect --format '{{.RestartCount}}' "$container_id" 2>/dev/null || echo '?')"
  if [[ "$state" != "running" ]]; then
    echo "  FAIL: container state=$state restarts=$restarts"
    ((failures += 1))
    continue
  fi
  echo "  OK: container running (restarts=$restarts)"

  proxy_env="$(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$container_id" \
    | sed -n 's/^TD_MARKET_DATA_SOCKS5_PROXY=//p' | head -n 1)"
  if [[ -z "$proxy_env" ]]; then
    echo "  FAIL: SOCKS5 proxy is not configured in the container"
    ((failures += 1))
  else
    echo "  OK: SOCKS5 proxy is configured"
  fi

  if [[ "$service" == spot-* ]]; then
    endpoint="https://api.binance.com/api/v3/ping"
  else
    endpoint="https://fapi.binance.com/fapi/v1/ping"
  fi
  if probe_output="$(docker exec "$container_id" python3 -c '
import sys
import urllib.request
import collector

if not collector.configured_socks5_proxy():
    raise SystemExit("SOCKS5 proxy is empty")
with collector.open_request(urllib.request.Request(sys.argv[1]), timeout=10) as response:
    if response.status != 200:
        raise SystemExit(f"Binance returned HTTP {response.status}")
    print(f"HTTP {response.status} via SOCKS5")
' "$endpoint" 2>&1)"; then
    echo "  OK: $probe_output"
  else
    echo "  FAIL: Binance API probe failed: $probe_output"
    ((failures += 1))
  fi

  if data_output="$(docker exec "$container_id" python3 -c '
import os
import sys
import time

root = "/var/lib/td-market-data/hot/" + sys.argv[1]
newest = 0
for directory, _, filenames in os.walk(root):
    for filename in filenames:
        path = os.path.join(directory, filename)
        try:
            newest = max(newest, os.path.getmtime(path))
        except OSError:
            pass
if not newest:
    print("no data files")
    raise SystemExit(1)
age = int(time.time() - newest)
print(f"latest file age={age}s")
if sys.argv[1] == "usdm-finalized-funding" and age > int(sys.argv[2]):
    print("funding settlement files update only when a settlement is published")
    raise SystemExit(2)
if age > int(sys.argv[2]):
    raise SystemExit(2)
' "$service" "$MAX_DATA_AGE_SECONDS" 2>&1)"; then
    echo "  OK: $data_output"
  else
    data_status=$?
    if [[ "$service" == "usdm-finalized-funding" && "$data_status" -eq 2 ]]; then
      echo "  INFO: $data_output (updates only when a settlement is published)"
    else
      echo "  FAIL: data check failed: $data_output"
      ((failures += 1))
    fi
  fi
done

echo
if (( failures > 0 )); then
  echo "RESULT: FAIL ($failures failure(s))"
  exit 1
fi
echo "RESULT: PASS (all ${#services[@]} services passed)"
