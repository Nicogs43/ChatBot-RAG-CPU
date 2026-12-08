@echo off
rem Double-click to install MarineChat. Everything is in install.ps1 next to this file.
if not exist "%~dp0install.ps1" (
    echo Prima estrai tutto lo zip: tasto destro su MarineChat-Installer.zip, "Estrai tutto".
    echo Poi fai doppio clic su "Installa MarineChat.cmd" nella cartella estratta.
    pause
    exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"
