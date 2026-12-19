@echo off
setlocal
set "ui=%~dp0backend\companions\Fyodor-Companion.ps1"
if not exist "%ui%" set "ui=%~dp0Fyodor-Companion.ps1"
if not exist "%ui%" (
    echo Missing Fyodor Companion. Check the installation.
    exit /b 1
)
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -STA -File "%ui%" %*
exit /b %errorlevel%
