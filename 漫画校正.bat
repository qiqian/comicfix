@echo off
setlocal
title Comic Orientation
where py.exe >nul 2>nul
if errorlevel 1 goto usepython
py -3.13 -B -X utf8 "%~dp0desktop.py" %*
goto done
:usepython
python -B -X utf8 "%~dp0desktop.py" %*
:done
if errorlevel 1 (
    echo.
    echo Launch failed. Check Python 3.13 and Tkinter.
    pause
    exit /b 1
)
exit /b 0
