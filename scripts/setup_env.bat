@echo off
echo ========================================================
echo Setting up Communication-Efficient MARL Environment
echo ========================================================

if not exist ".venv" (
    echo [*] Creating virtual environment .venv...
    python -m venv .venv
)

echo [*] Upgrading pip and installing requirements...
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r backend\requirements.txt

echo [*] Verifying environment...
.\.venv\Scripts\python.exe scripts\verify_env.py

echo [*] Setup completed successfully!
pause

