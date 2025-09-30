#!/bin/bash

# Build the container
docker build -t movie-recommendation-service .

# If any container with the same name is already running, stop and remove it
docker stop recommendation-service 2>/dev/null
docker rm recommendation-service 2>/dev/null

# Run the container
docker run -d -p 8080:8080 --name recommendation-service movie-recommendation-service
