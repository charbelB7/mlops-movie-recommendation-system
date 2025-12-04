@echo off
setlocal enabledelayedexpansion
REM Rolling restart script that restarts service A and service B sequentially.

echo Starting rolling restart of services A and B.

REM Navigate to the script directory
cd /d "%~dp0"

if not defined SERVICE_A_NAME set "SERVICE_A_NAME=service_a"
if not defined SERVICE_B_NAME set "SERVICE_B_NAME=service_b"

REM Fetch service versions from metadata
call versioning.bat
if %ERRORLEVEL% NEQ 0 exit /b 1

echo Stopping service A...
docker-compose stop "%SERVICE_A_NAME%" >nul 2>&1
docker-compose rm -f "%SERVICE_A_NAME%" >nul 2>&1

echo Starting service A with version %SERVICE_VERSION_A%...
docker-compose up -d --no-deps --build "%SERVICE_A_NAME%"

echo Stopping service B...
docker-compose stop "%SERVICE_B_NAME%" >nul 2>&1
docker-compose rm -f "%SERVICE_B_NAME%" >nul 2>&1

echo Starting service B with version %SERVICE_VERSION_B%...
docker-compose up -d --no-deps --build "%SERVICE_B_NAME%"

echo Rolling restart completed successfully.
echo Service A running version %SERVICE_VERSION_A%; Service B running version %SERVICE_VERSION_B%.
endlocal
exit /b 0