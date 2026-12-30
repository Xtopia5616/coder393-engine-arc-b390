@echo off
setlocal
python -X utf8 -B -u "%~dp0launcher\run.py" %*
exit /b %errorlevel%
