@echo off
setlocal
cd /d "%~dp0" || goto :fail
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto :check
echo Preparing an isolated Python environment in this folder ...
py -3.12 -m venv .venv 2>nul
if exist "%PY%" goto :check
python -m venv .venv
if not exist "%PY%" goto :no_python
:check
"%PY%" -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)"
if errorlevel 1 goto :no_python
"%PY%" -c "import sklearn, numpy, scipy, pywt, matplotlib, openpyxl, threadpoolctl" >nul 2>nul
if not errorlevel 1 goto :menu
echo Installing Python packages for the first run. Internet access is required.
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :fail
:menu
"%PY%" start.py
if errorlevel 1 goto :fail
echo.
pause
exit /b 0
:no_python
echo Install 64-bit Python 3.12 with the py launcher and venv, then try again.
:fail
echo See START_FA.html and the error above.
pause
exit /b 1
