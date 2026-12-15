@echo off
setlocal
set "STRATA_HOST=127.0.0.1"
cd /d "%~dp0"
set "STRATA_LOCAL_IQ3_PREFILL_4096=1"
"%~dp0runtime\python\python.exe" -X utf8 -B -u "%~dp0core.py" serve GSQ 262144 4 xhigh
exit /b %errorlevel%
