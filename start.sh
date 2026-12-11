#!/usr/bin/env bash
set -e

# Start FastAPI backend in background
uvicorn app:app --host 127.0.0.1 --port 8000 &

# Start Streamlit dashboard on Render's assigned PORT
exec streamlit run dashboard.py --server.port "${PORT:-8501}" --server.address 0.0.0.0 --server.headless true
