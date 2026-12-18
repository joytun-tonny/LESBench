@echo off
cd /d "%~dp0"
set PY=python
where python >nul 2>nul || set PY=py -3
%PY% run.py
if errorlevel 1 goto end
%PY% score.py
:end
pause
