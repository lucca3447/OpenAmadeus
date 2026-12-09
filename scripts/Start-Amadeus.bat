@echo off
setlocal
title OpenAmadeus Companion (Portable Launcher)

set "ROOT=%~dp0.."
cd /d "%ROOT%"

set "PY_EXE="
if exist "%ROOT%\server\.venv\Scripts\python.exe" set "PY_EXE=%ROOT%\server\.venv\Scripts\python.exe"
if not defined PY_EXE if exist "%ROOT%\server\rvc_env\Scripts\python.exe" set "PY_EXE=%ROOT%\server\rvc_env\Scripts\python.exe"
if not defined PY_EXE set "PY_EXE=python"

if not exist "%ROOT%\dist\index.html" (
    echo [OpenAmadeus] Compilando frontend dist/ pela primeira vez...
    call npm run build
)

set "AMADEUS_HOST=127.0.0.1"
set "AMADEUS_PORT=8000"
set "AMADEUS_DESKTOP=1"
set "AMADEUS_SERVE_DIST=1"

echo [OpenAmadeus] Iniciando servidor em http://127.0.0.1:8000 ...
start "" "http://127.0.0.1:8000"
cd /d "%ROOT%\server"
"%PY_EXE%" main.py
endlocal
