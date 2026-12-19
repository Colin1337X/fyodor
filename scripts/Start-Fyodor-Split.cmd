@echo off
setlocal
rem Put this launcher beside the Windows desktop executable and its backend
rem folder. Keep the CUDA companion and its dependencies together in llama.
set "APP=%~dp0"
for %%F in (fyodor-desktop.exe backend\fyodor-backend.exe llama\llama.dll llama\ggml.dll llama\ggml-base.dll llama\ggml-cpu.dll llama\ggml-cuda.dll) do (
    if not exist "%APP%%%F" (
        echo Missing "%APP%%%F"
        exit /b 1
    )
)
set "PATH=%APP%llama;%PATH%"
set "NYA_COMPUTE=cpu"
set "NYA_PAGE_SIZE=0"
set "NYA_CPU_THREADS=4"
set "FYODOR_LLAMA_LIBRARY=%APP%llama\llama.dll"
set "FYODOR_LLAMA_PAGE_SIZE=0"
set "FYODOR_UBATCH=512"
set "FYODOR_SPLIT=host-ffn"
set "GGML_OP_OFFLOAD_MIN_BATCH=32"
start "" /D "%APP%." "%APP%fyodor-desktop.exe"
