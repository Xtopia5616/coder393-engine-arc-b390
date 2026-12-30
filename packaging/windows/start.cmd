@echo off
setlocal
"%~dp0python\python.exe" -X utf8 -B -u "%~dp0launcher\portable.py" %*
set "rc=%errorlevel%"
if not "%rc%"=="0" if "%~1"=="" (
    echo Run download-models.cmd if the model files are missing. See README.txt.
    pause
)
exit /b %rc%
