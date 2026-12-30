@echo off
setlocal EnableExtensions DisableDelayedExpansion
"%~dp0python\python.exe" -X utf8 -B -u "%~dp0launcher\portable.py" --spellbreak %*
set "rc=%errorlevel%"
if "%rc%"=="0" exit /b 0
if not "%~1"=="" exit /b %rc%
if not exist "%~dp0python\python.exe" echo Extract the entire release ZIP before starting.
echo For missing Spellbreak weights, run download-spellbreak.cmd. See README.txt.
pause
exit /b %rc%
