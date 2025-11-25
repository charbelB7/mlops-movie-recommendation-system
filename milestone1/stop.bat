@echo off
REM Stop and remove the container
docker stop recommendation-service >nul 2>&1
docker rm recommendation-service >nul 2>&1
