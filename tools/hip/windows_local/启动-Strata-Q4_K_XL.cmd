@echo off
setlocal
cd /d "%~dp0"
"%~dp0runtime\python\python.exe" -X utf8 -B -u "%~dp0core.py" serve Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL 262144 4 xhigh
