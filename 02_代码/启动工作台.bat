@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "dist\FrictionLabAI\FrictionLabAI.exe" (
  echo 正在启动 FrictionLab AI 独立桌面应用...
  start "" "dist\FrictionLabAI\FrictionLabAI.exe"
  exit /b 0
)
echo 未找到打包版，使用 Python 源码启动 FrictionLab AI 桌面工作台...
python src\desktop_app.py
if errorlevel 1 pause
