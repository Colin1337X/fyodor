@echo off
setlocal
if not exist "%~dp0backend\fyodor-tui.exe" (
    echo Missing the terminal executable under backend.
    exit /b 1
)
"%~dp0backend\fyodor-tui.exe" %*
exit /b %ERRORLEVEL%
