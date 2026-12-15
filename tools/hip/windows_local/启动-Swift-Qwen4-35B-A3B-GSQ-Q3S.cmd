@echo off
setlocal
cd /d "%~dp0"
"%~dp0runtime\python\python.exe" -X utf8 -B -u "%~dp0core.py" serve Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-Q8_0 262144
