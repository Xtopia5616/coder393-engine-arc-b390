@echo off
setlocal EnableExtensions DisableDelayedExpansion
echo Timing a 9507-token input with prompt caching disabled. Start the server first.
"%~dp0python\python.exe" -X utf8 -B -u "%~dp0scripts\prefill.py" %*
set "rc=%errorlevel%"
if "%~1"=="" pause
exit /b %rc%
