@echo off
REM Build and run the container
docker-compose build

REM Run the container
docker-compose up -d
