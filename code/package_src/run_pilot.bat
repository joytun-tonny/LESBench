@echo off
cd /d "%~dp0"
set PY=python
where python >nul 2>nul || set PY=py -3
%PY% run.py --pilot
if errorlevel 1 goto end
%PY% score.py --pilot
:end
pause
