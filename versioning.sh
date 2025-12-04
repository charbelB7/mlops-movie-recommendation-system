#!/bin/bash
# Helper script to fetch service versions from metadata

set -euo pipefail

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

# Export versions for use by calling script
export SERVICE_VERSION_A="${A_VERSION}"
export SERVICE_VERSION_B="${B_VERSION}"
