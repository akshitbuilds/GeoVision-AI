#!/usr/bin/env bash
# Starts backend (port 8000) and frontend (port 5173). Run once: see README for first-time install.
cd "$(dirname "$0")"
(cd backend && uvicorn main:app --port 8000) &
(cd frontend && npm run dev)
