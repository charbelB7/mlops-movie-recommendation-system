# Bring down the existing container if it is running
docker-compose down

# Build the data_services image first (needed for cloud_service fetch)
echo "Building data_services image..."
docker-compose build data_pipeline

# Fetch data and artifacts from S3 before starting services (run in Docker)
echo "Fetching data and artifacts from S3..."
docker-compose run --rm data_pipeline python cloud_service.py --fetch all || echo "Warning: Failed to fetch from S3. Continuing anyway..."

# Fetch service versions from metadata
source ./versioning.sh

# Build and run all containers
# -d runs the container in detached mode, so the terminal is freed
# Since the version variables are already in scope from versioning.bat, docker-compose will automatically pick them up.
docker-compose build --no-cache
docker-compose up -d
