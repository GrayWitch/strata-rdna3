@echo off
setlocal
set "STRATA_HOST=127.0.0.1"
cd /d "%~dp0"
set "STRATA_LOCAL_IQ3_PREFILL_4096=0"
set "STRATA_LOCAL_XL_PREFILL_8192=1"
set "STRATA_LOCAL_XL_PCIE_KERNEL=1"
"%~dp0runtime\python\python.exe" -X utf8 -B -u "%~dp0core.py" serve Qwen4-35B-A3B-UD-Q4_K_XL-IQ4_NL 262144 4 xhigh
exit /b %errorlevel%