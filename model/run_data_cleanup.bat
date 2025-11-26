@echo off
REM Data Cleanup Script for Windows
REM Cleans merged data and prepares it for training

echo Running data cleanup...

REM Change to the script directory to ensure relative paths work
cd /d "%~dp0"

REM If no arguments provided, script will use its built-in defaults
REM (data/Test/merged_data_test_2025-10-18.parquet -> data/Test/)
if "%1"=="" (
    echo Using script defaults: data\Test\merged_data_test_2025-10-18.parquet
    python data_cleanup.py
) else if "%2"=="" (
    echo Using custom input: %1
    python data_cleanup.py --input "%1"
) else (
    echo Using custom input: %1 and output: %2
    python data_cleanup.py --input "%1" --output-dir "%2"
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Data cleanup failed!
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo Data cleanup completed successfully!
pause

