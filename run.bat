@echo off
echo ==============================================
echo Starting AI ATS Resume Analyzer Pipeline
echo ==============================================

echo Activating Python virtual environment...
call venv\Scripts\activate.bat

echo Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "ATS Backend (FastAPI)" cmd /k "venv\Scripts\activate.bat && python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"

timeout /t 3 /nobreak >nul

echo Starting Streamlit Frontend on http://localhost:8501 ...
start "ATS Frontend (Streamlit)" cmd /k "venv\Scripts\activate.bat && streamlit run frontend/streamlit_app.py"

echo ==============================================
echo Both services launched in separate windows!
echo Backend:  http://127.0.0.1:8000/docs
echo Frontend: http://localhost:8501
echo ==============================================
