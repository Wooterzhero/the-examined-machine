@echo off
rem Thin wrapper so "lab <command>" works from any shell without changing the
rem system script policy: -ExecutionPolicy Bypass applies to this process only.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0lab.ps1" %*
exit /b %ERRORLEVEL%
