@echo off
setlocal
cd /d "%~dp0"
"%~dp0runtime\python\python.exe" -X utf8 -B -u "%~dp0core.py" serve GSQ 262144
