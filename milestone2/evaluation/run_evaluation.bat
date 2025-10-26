@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
pushd "%SCRIPT_DIR%"

set "PYTHON_BIN=%PYTHON%"
if "%PYTHON_BIN%"=="" set "PYTHON_BIN=python"

"%PYTHON_BIN%" "%SCRIPT_DIR%compare_models.py" %*
set "EXITCODE=%ERRORLEVEL%"

popd
exit /b %EXITCODE%

