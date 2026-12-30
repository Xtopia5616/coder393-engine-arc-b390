@echo off
setlocal EnableExtensions DisableDelayedExpansion
python -X utf8 -B -u "%~dp0launcher\run.py" %*
set "rc=%errorlevel%"
if "%rc%"=="0" exit /b 0
if not "%~1"=="" exit /b %rc%
if "%rc%"=="9009" echo Install Python 3.10 or newer and add it to PATH.
if not exist "%~dp0runtime\llama-server.exe" echo Build the runtime first. See engine\README.md or use the Windows release ZIP.
echo For missing original weights, run python "%~dp0scripts\models.py" --download
pause
exit /b %rc%
