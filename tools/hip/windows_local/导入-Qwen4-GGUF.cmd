@echo off
setlocal
chcp 65001 >nul
"%~dp0runtime\python\python.exe" -B -X utf8 -u "%~dp0import_qwen4.py" %*
set "rc=%errorlevel%"
if not defined STRATA_BATCH_MODE pause
exit /b %rc%
