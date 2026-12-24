@echo off
rem Keep this file ASCII with CRLF line ends: cmd breaks on Cyrillic here.
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PY=python
%PY% --version >nul 2>nul
if errorlevel 1 set PY=py
%PY% --version >nul 2>nul
if errorlevel 1 goto nopython
%PY% -c "import numpy, PIL" >nul 2>nul
if errorlevel 1 %PY% -m pip install -r requirements.txt
%PY% app.py %*
if errorlevel 1 pause
exit /b

:nopython
echo Python not found. Install it from https://www.python.org and run this file again.
pause
