@echo off
setlocal
"%~dp0python\python.exe" -X utf8 -B -u "%~dp0scripts\smoke.py" %*
exit /b %errorlevel%
