$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting TrackVision AI Backend (http://127.0.0.1:8000)..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "$Root\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $Root -PassThru

Write-Host "Starting TrackVision AI Frontend (http://127.0.0.1:5173)..." -ForegroundColor Green
$frontend = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev" `
    -WorkingDirectory "$Root\frontend" -PassThru

Write-Host ""
Write-Host "TrackVision AI is running:" -ForegroundColor White
Write-Host "  Frontend Dashboard : http://localhost:5173" -ForegroundColor Cyan
Write-Host "  Backend API Docs   : http://127.0.0.1:8000/docs" -ForegroundColor Cyan
Write-Host "  Demo Credentials   : admin / trackvision2026" -ForegroundColor Yellow
Write-Host ""
Write-Host "Press Ctrl+C to stop both services."
try {
    Wait-Process -Id $backend.Id, $frontend.Id
} finally {
    if (-not $backend.HasExited) { Stop-Process -Id $backend.Id -Force }
    if (-not $frontend.HasExited) { Stop-Process -Id $frontend.Id -Force }
}
