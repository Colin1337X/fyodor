@echo off
setlocal
if not exist "%~dp0backend\fyodor.exe" (
    echo Missing the command-line executable under backend.
    exit /b 1
)
"%~dp0backend\fyodor.exe" cli %*
exit /b %ERRORLEVEL%
