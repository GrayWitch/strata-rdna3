@echo off
setlocal
chcp 65001 >nul
set "STRATA_LOCAL_AUTO_PCIE=1"
cd /d "%~dp0"
call "%~dp0启动-模型管理器.cmd"
exit /b %errorlevel%
