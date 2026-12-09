@echo off
setlocal
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -X utf8 "%~dp0auto_research.py" --run-dir research_round3 --config research_round3_config.json %*
exit /b %errorlevel%
