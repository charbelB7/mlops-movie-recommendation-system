# Bring down the existing container if it is running
docker-compose down

# Fetch service versions from metadata
source ./versioning.sh

# Build and run all containers
# -d runs the container in detached mode, so the terminal is freed
# Since the version variables are already in scope from versioning.bat, docker-compose will automatically pick them up.
docker-compose build --no-cache
docker-compose up -d
