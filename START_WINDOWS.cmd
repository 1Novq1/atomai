@echo off
setlocal
cd /d "%~dp0"
if not exist "runtime\python.exe" (
  echo Extract the complete FruitLens Windows archive first.
  pause
  exit /b 1
)
"runtime\python.exe" "launch.py"
if errorlevel 1 pause
