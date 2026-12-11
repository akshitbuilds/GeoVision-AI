@echo off
REM Starts backend (port 8000) and frontend (port 5173). First-time install: see README.
start "GeoVision backend" cmd /k "cd backend && uvicorn main:app --port 8000"
start "GeoVision frontend" cmd /k "cd frontend && npm run dev"
