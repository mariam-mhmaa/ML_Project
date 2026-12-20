@echo off
setlocal
rem --- Find the project folder ---
rem We start in the folder that contains this file so the project can move between laptops
cd /d "%~dp0" || exit /b 1
echo City Hotel - optional first-time setup
rem --- Choose which Python to use ---
rem We check for an existing project environment before trying the Windows Python launcher
if exist ".python-runtime\env\Scripts\python.exe" goto local
if exist ".venv\Scripts\python.exe" goto venv
py -3.13 -V >nul 2>&1
if not errorlevel 1 goto pylauncher
python -V >nul 2>&1
if errorlevel 1 goto missing
python -u tools\setup_hotel.py %1
goto done
:pylauncher
py -3.13 -u tools\setup_hotel.py %1
goto done
:local
".python-runtime\env\Scripts\python.exe" -u tools\setup_hotel.py %1
goto done
:venv
".venv\Scripts\python.exe" -u tools\setup_hotel.py %1
goto done
rem --- Handle missing Python or setup errors ---
:missing
echo Install 64-bit Python 3.13 from python.org with the Python launcher and try again.
goto failed
:done
if not errorlevel 1 exit /b 0
:failed
if /i not "%~1"=="--check" pause
exit /b 1
