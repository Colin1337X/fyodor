@echo off
setlocal
pushd "%~dp0.." || exit /b 1
node scripts\function_atlas\atlas.mjs start --open
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
