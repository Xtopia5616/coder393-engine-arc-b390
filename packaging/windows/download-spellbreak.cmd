@echo off
setlocal EnableExtensions DisableDelayedExpansion
echo Verify or download the merged Spellbreak model and the shared draft from Hugging Face.
echo About 14.9 GB for both. See README.txt for model terms and local paths.
"%~dp0python\python.exe" -X utf8 -B -u "%~dp0scripts\models.py" --download --spellbreak %*
set "rc=%errorlevel%"
if not "%~1"=="" exit /b %rc%
if "%rc%"=="0" echo Models verified. Run start-spellbreak.cmd to start the server.
if not "%rc%"=="0" pause
exit /b %rc%
