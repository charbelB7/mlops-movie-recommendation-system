@echo off
REM Helper script to fetch service versions from metadata

if not defined CONTAINER_A set "CONTAINER_A=movie_recommendation_a"
if not defined CONTAINER_B set "CONTAINER_B=movie_recommendation_b"

echo Reading metadata for service A...
set "SERVICE_VERSION_A="
for /f "usebackq delims=" %%i in (
    `python utilities\read_metadata.py --metadata "%CONTAINER_A%" --metadata-field version`
) do (
    set "SERVICE_VERSION_A=%%i"
)

if "%SERVICE_VERSION_A%"=="" (
    echo Failed to read version from service A metadata. Aborting.
    exit /b 1
)

echo Reading metadata for service B...
set "SERVICE_VERSION_B="
for /f "usebackq delims=" %%i in (
    `python utilities\read_metadata.py --metadata "%CONTAINER_B%" --metadata-field version`
) do (
    set "SERVICE_VERSION_B=%%i"
)

if "%SERVICE_VERSION_B%"=="" (
    echo Failed to read version from service B metadata. Aborting.
    exit /b 1
)

echo Service A version: %SERVICE_VERSION_A%
echo Service B version: %SERVICE_VERSION_B%

REM Variables are exported to calling script through setlocal enabledelayedexpansion
exit /b 0
