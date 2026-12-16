@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "STRATA_LOCAL_IQ3_PREFILL_4096=1"
set "STRATA_LOCAL_XL_PREFILL_8192=1"
call "%~dp0启动-自动专家选路.cmd"
exit /b %errorlevel%
