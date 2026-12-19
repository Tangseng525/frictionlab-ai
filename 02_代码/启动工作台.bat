@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动 FrictionLab AI 桌面工作台...
python src\desktop_app.py
if errorlevel 1 pause
