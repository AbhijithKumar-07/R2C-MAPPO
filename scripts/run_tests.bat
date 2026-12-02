@echo off
echo ========================================================
echo Running MARL Backend and Research Test Suite
echo ========================================================

.\.venv\Scripts\python.exe -m pytest backend\tests -v
pause

