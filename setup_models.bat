@echo off
setlocal
echo [LocalMesh] Configuring Ollama VRAM optimizations for 4 GB GPU...
setx OLLAMA_FLASH_ATTENTION "1" >nul
setx OLLAMA_KV_CACHE_TYPE "q8_0" >nul
set "OLLAMA_FLASH_ATTENTION=1"
set "OLLAMA_KV_CACHE_TYPE=q8_0"

where ollama >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Ollama CLI not found on PATH.
    echo Download Ollama from https://ollama.com/download and re-run this script.
    pause
    exit /b 1
)

echo [LocalMesh] Pulling lightweight multi-model network nodes...
ollama pull all-minilm
ollama pull gemma3:1b
ollama pull qwen3.5:2b
ollama pull phi4-mini

echo.
echo [LocalMesh] Done! Restart Ollama if it was already running so KV cache env vars apply.
echo Then double-click the LocalMesh desktop icon (or run.bat) to launch.
pause
endlocal
