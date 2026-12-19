@echo off
setlocal
if not exist "%~dp0backend\fyodor-tui.exe" (
    echo Missing the terminal executable under backend.
    exit /b 1
)
"%~dp0backend\fyodor-tui.exe" --store "%~dp0workspace.db" --namespace local
exit /b %ERRORLEVEL%
