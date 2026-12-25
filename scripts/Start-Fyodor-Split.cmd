@echo off
setlocal
rem Put this launcher beside the Windows desktop executable and its backend
rem folder. Older installs can still keep an external CUDA build in llama.
set "APP=%~dp0"
set "GUI=backend\fyodor-gui.exe"
if not exist "%APP%%GUI%" set "GUI=fyodor-desktop.exe"
for %%F in (%GUI% backend\fyodor-backend.exe) do (
    if not exist "%APP%%%F" (
        echo Missing "%APP%%%F"
        exit /b 1
    )
)
if not defined FYODOR_TAFFY_LIBRARY if not defined FYODOR_LLAMA_LIBRARY if not exist "%APP%backend\taffy\taffy-cuda.dll" (
    if not exist "%APP%llama\llama.dll" (
        echo Install Fyodor with Taffy CUDA split support first.
        exit /b 1
    )
    set "FYODOR_LLAMA_LIBRARY=%APP%llama\llama.dll"
    set "PATH=%APP%llama;%PATH%"
)
set "NYA_COMPUTE=cpu"
set "NYA_PAGE_SIZE=0"
set "NYA_CPU_THREADS=4"
set "FYODOR_LLAMA_PAGE_SIZE=0"
set "FYODOR_UBATCH=512"
set "FYODOR_SPLIT=host-ffn"
set "GGML_OP_OFFLOAD_MIN_BATCH=32"
start "" /D "%APP%." "%APP%%GUI%"
