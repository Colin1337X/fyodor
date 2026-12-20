@echo off
setlocal
if not exist "%~dp0backend\fyodor.exe" (
    echo Missing the command-line executable under backend.
    exit /b 1
)
pushd "%~dp0backend" || exit /b 1
set "PATH=%CD%;%PATH%"
fyodor.exe help
echo.
echo Use fyodor train --capabilities to check native training devices. Type exit to close this shell.
"%ComSpec%" /d /k
popd
