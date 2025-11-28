#!/bin/bash
# Rolling restart script that restarts service A and service B sequentially.

set -euo pipefail

echo "Starting rolling restart of services A and B."

# Navigate to the script directory
cd "$(dirname "$0")"

SERVICE_A_NAME=${SERVICE_A_NAME:-service_a}
SERVICE_B_NAME=${SERVICE_B_NAME:-service_b}
CONTAINER_A=${CONTAINER_A:-movie_recommendation_a}
CONTAINER_B=${CONTAINER_B:-movie_recommendation_b}

fetch_metadata_field() {
    local container=$1
    local field=$2
    python3 utilities/read_metadata.py \
        --metadata "$container" \
        --metadata-field "$field"
}

echo "Reading metadata for service A..."
if ! A_VERSION=$(fetch_metadata_field "$CONTAINER_A" "version"); then
    echo "Failed to read version from service A metadata. Aborting."
    exit 1
fi
A_VERSION=$(echo "$A_VERSION" | tr -d '\r')

echo "Reading metadata for service B..."
if ! B_VERSION=$(fetch_metadata_field "$CONTAINER_B" "version"); then
    echo "Failed to read version from service B metadata. Aborting."
    exit 1
fi
B_VERSION=$(echo "$B_VERSION" | tr -d '\r')

echo "Service A version: ${A_VERSION}"
echo "Service B version: ${B_VERSION}"

echo "Stopping service A..."
docker-compose stop "$SERVICE_A_NAME" >/dev/null 2>&1 || true
docker-compose rm -f "$SERVICE_A_NAME" >/dev/null 2>&1 || true

echo "Starting service A with version ${A_VERSION}..."
SERVICE_VERSION_A="${A_VERSION}" \
docker-compose up -d --no-deps --build "$SERVICE_A_NAME"

echo "Stopping service B..."
docker-compose stop "$SERVICE_B_NAME" >/dev/null 2>&1 || true
docker-compose rm -f "$SERVICE_B_NAME" >/dev/null 2>&1 || true

echo "Starting service B with version ${B_VERSION}..."
SERVICE_VERSION_B="${B_VERSION}" \
docker-compose up -d --no-deps --build "$SERVICE_B_NAME"

echo "Rolling restart completed successfully."
echo "Service A running version ${A_VERSION}; Service B running version ${B_VERSION}."