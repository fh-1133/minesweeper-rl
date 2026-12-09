@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    py -3.11 -m venv .venv || goto fail
)
.venv\Scripts\python.exe -m pip install --upgrade pip || goto fail
.venv\Scripts\python.exe -m pip install "numpy>=1.26,<3" || goto fail
.venv\Scripts\python.exe -m pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu || goto fail
.venv\Scripts\python.exe check_setup.py || goto fail
echo Setup complete.
exit /b 0
:fail
echo Setup failed. Check Python 3.11 and internet connection.
exit /b 1
