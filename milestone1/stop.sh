#!/bin/bash

# Stop and remove the container
docker stop recommendation-service 2>/dev/null
docker rm recommendation-service 2>/dev/null
