@echo off
start "Cardiac Nexus - backend" cmd /k "cd /d "%~dp0nexus-web-portal\backend" && .venv\Scripts\python -m uvicorn main:app --port 8000"
timeout /t 8 >nul
start "Cardiac Nexus - tunnel" cmd /k "ngrok http --url=https://grabbable-racemose-roslyn.ngrok-free.dev 8000"