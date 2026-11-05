Write-Host "==============================================" -ForegroundColor Cyan
Write-Host "Starting AI ATS Resume Analyzer Pipeline" -ForegroundColor Cyan
Write-Host "==============================================" -ForegroundColor Cyan

# Launch FastAPI backend in a separate PowerShell window
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PSScriptRoot'; .\venv\Scripts\Activate.ps1; python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"

Start-Sleep -Seconds 3

# Launch Streamlit frontend in a separate PowerShell window
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PSScriptRoot'; .\venv\Scripts\Activate.ps1; streamlit run frontend/streamlit_app.py"

Write-Host "Both services launched!" -ForegroundColor Green
Write-Host "Backend API docs: http://127.0.0.1:8000/docs" -ForegroundColor Yellow
Write-Host "Streamlit UI:     http://localhost:8501" -ForegroundColor Yellow
