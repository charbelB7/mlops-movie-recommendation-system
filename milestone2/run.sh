# Bring down the existing container if it is running
docker-compose down

# Build and run the container
# -d runs the container in detached mode, so the terminal is freed
docker-compose build --no-cache
docker-compose up -d
