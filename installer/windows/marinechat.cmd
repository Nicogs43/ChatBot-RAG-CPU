@echo off
rem Desktop shortcut target of an installed MarineChat. Closing this window stops the chat.
title MarineChat - chiudi questa finestra per uscire
set "MC=%LOCALAPPDATA%\MarineChat"
"%MC%\app\.venv\Scripts\python.exe" "%MC%\app\installer\launch.py" --data-root "%MC%\data"
if errorlevel 1 pause
