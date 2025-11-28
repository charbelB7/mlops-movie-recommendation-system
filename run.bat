@echo off
REM Bring down the existing container if it is running
docker-compose down

REM Build the data_services image first (needed for cloud_service fetch)
echo Building data_services image...
docker-compose build data_pipeline

REM Fetch data and artifacts from S3 before starting services (run in Docker)
echo Fetching data and artifacts from S3...
docker-compose run --rm data_pipeline python cloud_service.py --fetch all
if %ERRORLEVEL% NEQ 0 (
    echo Warning: Failed to fetch from S3. Continuing anyway...
)

REM Build and run all containers
REM -d runs the container in detached mode, so the terminal is freed
docker-compose build --no-cache
docker-compose up -d
