#!/bin/bash
# Rolling restart script that restarts service A and service B sequentially.

set -euo pipefail

echo "Starting rolling restart of services A and B."

# Navigate to the script directory
cd "$(dirname "$0")"

SERVICE_A_NAME=${SERVICE_A_NAME:-service_a}
SERVICE_B_NAME=${SERVICE_B_NAME:-service_b}

# Fetch service versions from metadata
source ./versioning.sh

echo "Stopping service A..."
docker-compose stop "$SERVICE_A_NAME" >/dev/null 2>&1 || true
docker-compose rm -f "$SERVICE_A_NAME" >/dev/null 2>&1 || true

echo "Starting service A with version ${SERVICE_VERSION_A}..."
docker-compose up -d --no-deps --build "$SERVICE_A_NAME"

echo "Stopping service B..."
docker-compose stop "$SERVICE_B_NAME" >/dev/null 2>&1 || true
docker-compose rm -f "$SERVICE_B_NAME" >/dev/null 2>&1 || true

echo "Starting service B with version ${SERVICE_VERSION_B}..."
docker-compose up -d --no-deps --build "$SERVICE_B_NAME"

echo "Rolling restart completed successfully."
echo "Service A running version ${SERVICE_VERSION_A}; Service B running version ${SERVICE_VERSION_B}."