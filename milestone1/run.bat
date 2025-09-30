@echo off
REM Build the container
docker build -t movie-recommendation-service .

REM If any container with the same name is already running, stop and remove it
docker stop recommendation-service >nul 2>&1
docker rm recommendation-service >nul 2>&1

REM Run the container
docker run -d -p 8080:8080 --name recommendation-service movie-recommendation-service
