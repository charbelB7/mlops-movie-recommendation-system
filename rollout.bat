@echo off
setlocal enabledelayedexpansion
REM Rolling restart script that restarts service A and service B sequentially.

echo Starting rolling restart of services A and B.

REM Navigate to the script directory
cd /d "%~dp0"

if not defined SERVICE_A_NAME set "SERVICE_A_NAME=service_a"
if not defined SERVICE_B_NAME set "SERVICE_B_NAME=service_b"
if not defined CONTAINER_A set "CONTAINER_A=movie_recommendation_a"
if not defined CONTAINER_B set "CONTAINER_B=movie_recommendation_b"

echo Reading metadata for service A...
set "A_VERSION="
for /f "usebackq delims=" %%i in (
    `python utilities\read_metadata.py --metadata "%CONTAINER_A%" --metadata-field version`
) do (
    set "A_VERSION=%%i"
)

if "%A_VERSION%"=="" (
    echo Failed to read version from service A metadata. Aborting.
    exit /b 1
)

echo Reading metadata for service B...
set "B_VERSION="
for /f "usebackq delims=" %%i in (
    `python utilities\read_metadata.py --metadata "%CONTAINER_B%" --metadata-field version`
) do (
    set "B_VERSION=%%i"
)

if "%B_VERSION%"=="" (
    echo Failed to read version from service B metadata. Aborting.
    exit /b 1
)

echo Service A version: %A_VERSION%
echo Service B version: %B_VERSION%

echo Stopping service A...
docker-compose stop "%SERVICE_A_NAME%" >nul 2>&1
docker-compose rm -f "%SERVICE_A_NAME%" >nul 2>&1

echo Starting service A with version %A_VERSION%...
set "SERVICE_VERSION_A=%A_VERSION%"
docker-compose up -d --no-deps --build "%SERVICE_A_NAME%"
set "SERVICE_VERSION_A="

echo Stopping service B...
docker-compose stop "%SERVICE_B_NAME%" >nul 2>&1
docker-compose rm -f "%SERVICE_B_NAME%" >nul 2>&1

echo Starting service B with version %B_VERSION%...
set "SERVICE_VERSION_B=%B_VERSION%"
docker-compose up -d --no-deps --build "%SERVICE_B_NAME%"
set "SERVICE_VERSION_B="

echo Rolling restart completed successfully.
echo Service A running version %A_VERSION%; Service B running version %B_VERSION%.
endlocal
exit /b 0