@echo off
setlocal
echo Verify existing GGUF files and download any missing files from Hugging Face.
echo Up to 14.9 GB. See README.txt for model terms and local paths.
"%~dp0python\python.exe" -X utf8 -B -u "%~dp0scripts\models.py" --download %*
set "rc=%errorlevel%"
if "%rc%"=="0" echo Models verified. Run start.cmd to start the server.
if not "%rc%"=="0" if "%~1"=="" pause
exit /b %rc%
