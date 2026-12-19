@echo off
REM Build standalone FrictionLab AI desktop app (Windows onedir, ONNX runtime).
REM Usage: run from 02_代码 directory -> packaging\build_exe.bat
cd /d "%~dp0\.."
python packaging\build_exe.py
if errorlevel 1 pause
