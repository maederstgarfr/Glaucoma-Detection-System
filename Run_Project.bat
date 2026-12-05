
@echo off
title Glaucoma AI Project Launcher

cd /d E:\Glaucoma_Local

echo Starting Glaucoma AI Backend...
start "Glaucoma Backend" cmd /k "cd /d E:\Glaucoma_Local && .venv\Scripts\activate && python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"

timeout /t 3 /nobreak >nul

echo Starting Glaucoma AI Frontend...
start "Glaucoma Frontend" cmd /k "cd /d E:\Glaucoma_Local\frontend && npm run dev -- --host 127.0.0.1"

timeout /t 5 /nobreak >nul

start http://127.0.0.1:5173

echo Glaucoma AI Project Started!
exit
